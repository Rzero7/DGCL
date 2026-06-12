import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np

import utility.utility_function.losses as losses
import utility.utility_function.tools as tools
import utility.utility_train.trainer as trainer
import utility.utility_data.data_graph



class DGCL(nn.Module):
    def __init__(self, config, dataset, device):
        super(DGCL, self).__init__()
        self.config = config
        self.dataset = dataset
        self.device = device

        # 读取超参数
        self.embedding_size = int(self.config['embedding_size'])
        self.n_layers = int(self.config['GCN_layer'])
        self.K_scm = int(self.config['K_scm'])
        self.K_psm = int(self.config['K_psm'])
        self.lambda_prior = float(self.config['lambda_prior'])
        self.eps_scm = float(self.config['eps_scm'])
        self.eps_psm = float(self.config['eps_psm'])
        self.lambda_cl = float(self.config['ssl_lambda'])
        self.tau = float(self.config['temperature'])
        self.reg_lambda = float(self.config['reg_lambda'])
        
        # 初始化嵌入层
        self.user_embedding = nn.Embedding(num_embeddings=self.dataset.num_users,
                                           embedding_dim=self.embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=self.dataset.num_items,
                                           embedding_dim=self.embedding_size)

        # Xavier 初始化
        nn.init.xavier_uniform_(self.user_embedding.weight, gain=1)
        nn.init.xavier_uniform_(self.item_embedding.weight, gain=1)
        
        # 构建归一化邻接矩阵
        self.Graph = utility.utility_data.data_graph.sparse_adjacency_matrix(self.dataset)
        self.Graph = tools.convert_sp_mat_to_sp_tensor(self.Graph)
        self.Graph = self.Graph.coalesce().to(self.device)
        
        # 预计算交互矩阵、度和Top-K相似节点
        self.interaction_matrix = self.dataset.user_item_net.astype(np.float32)
        self.user_degree = self._get_degree(is_user=True)
        self.item_degree = self._get_degree(is_user=False)
        self.user_max_d = self.user_degree.max()
        self.item_max_d = self.item_degree.max()
        self.user_topk_idx, self.user_topk_w = self._precompute_similar(is_user=True)
        self.item_topk_idx, self.item_topk_w = self._precompute_similar(is_user=False)
        
        self.user_noise_idx = self._precompute_interacted_topk(is_user=True)
        self.item_noise_idx = self._precompute_interacted_topk(is_user=False)

        # SCM分支模块
        self.user_attn = nn.Linear(self.embedding_size, self.embedding_size)
        self.item_attn = nn.Linear(self.embedding_size, self.embedding_size)
        self.scm_gate = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())


        # PSM分支模块
        self.psm_q = nn.Linear(self.embedding_size, self.embedding_size)
        self.psm_k = nn.Linear(self.embedding_size, self.embedding_size)
        self.psm_gate = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())

        self.activation = nn.Sigmoid()
        
        
    
    def _get_degree(self, is_user):
        if is_user:
            return torch.FloatTensor(np.array(self.interaction_matrix.sum(axis=1)).flatten()).to(self.device)
        else:
            return torch.FloatTensor(np.array(self.interaction_matrix.sum(axis=0)).flatten()).to(self.device)
        
    def _precompute_similar(self, is_user):
        mat = self.interaction_matrix
        co = mat.dot(mat.T) if is_user else mat.T.dot(mat)
        d = np.array(co.sum(axis=1)).flatten()
        d_inv = np.power(d + 1e-8, -0.5)
        co = sp.diags(d_inv).dot(co).dot(sp.diags(d_inv))
        co.setdiag(0)
        co = co.tocsr()
        n = self.dataset.num_users if is_user else self.dataset.num_items
        idx = np.zeros((n, self.K_scm), dtype=np.int64)
        w = np.zeros((n, self.K_scm), dtype=np.float32)
        for i in range(n):
            r = co[i]
            if r.nnz == 0:
                continue
            ids, vs = r.indices, r.data
            topk = np.argsort(vs)[::-1][:self.K_scm]
            idx[i, :len(topk)] = ids[topk]
            w[i, :len(topk)] = vs[topk]
        return torch.LongTensor(idx).to(self.device), torch.FloatTensor(w).to(self.device)
    
    def _precompute_interacted_topk(self, is_user):
        """
        提取每个节点交互过的、度数最高的 Top-K 异质邻居
        (噪音通常潜伏在极其流行的交互枢纽 Hubs 中)
        """
        # 如果是 User，看他交互过的 Item；反之亦然
        mat = self.interaction_matrix if is_user else self.interaction_matrix.T
        target_degree = self.item_degree.cpu().numpy() if is_user else self.user_degree.cpu().numpy()
        
        n = mat.shape[0]
        idx = np.zeros((n, self.K_psm), dtype=np.int64)
        
        for i in range(n):
            r = mat.getrow(i)
            if r.nnz == 0:
                continue
            interacted_ids = r.indices
            
            # 按照这些邻居的度数(degree)降序排列，找出最流行的
            degrees = target_degree[interacted_ids]
            topk_args = np.argsort(degrees)[::-1][:self.K_psm]
            
            topk_ids = interacted_ids[topk_args]
            idx[i, :len(topk_ids)] = topk_ids
            
        return torch.LongTensor(idx).to(self.device)
    
    def scm_enhance(self, u_agg, i_agg):
        def enhance(agg_emb, attn, topk_idx, topk_w, deg, max_d):
            sim_emb = agg_emb[topk_idx]
            q = attn(agg_emb)
            k = attn(sim_emb)
            score = (q.unsqueeze(1) * k).sum(-1) / np.sqrt(self.embedding_size)
            score += self.lambda_prior * topk_w
            weight = F.softmax(score, dim=-1)
            sim_agg = (weight.unsqueeze(-1) * sim_emb).sum(1)
            
            norm_d = (deg / max_d).unsqueeze(-1)
            gate = self.scm_gate(1 - norm_d)
            
            delta = gate * self.eps_scm * F.normalize(sim_agg, p=2, dim=-1)
            enhanced = agg_emb + delta
            

            return enhanced

        u_enh = enhance(u_agg, self.user_attn, self.user_topk_idx, self.user_topk_w, self.user_degree, self.user_max_d)
        i_enh = enhance(i_agg, self.item_attn, self.item_topk_idx, self.item_topk_w, self.item_degree, self.item_max_d)
        return u_enh, i_enh

    def psm_enhance(self, u_agg, i_agg):
        # 注意：这里需要传入异质节点的 embedding
        # 对于 user 来说，它的噪音邻居是 item_embedding
        def enhance(agg, noise_idx, deg, max_d, heter_emb):
            # 1. 提取具体的、独立的异质邻居表征 (N, K, d)
            specific_neighbors = heter_emb[noise_idx]
            
            # 2. 细粒度审视：这个邻居对当前节点来说，是噪音吗？
            q = self.psm_q(agg).unsqueeze(1)    # (N, 1, d)
            k = self.psm_k(specific_neighbors)  # (N, K, d)
            
            attn_score = (q * k).sum(-1) / np.sqrt(self.embedding_size)
            
            # 这里不用 Softmax
            # 因为一个节点可能有多个邻居都是噪音，也可能全不是噪音。
            noise_weight = torch.sigmoid(attn_score) # (N, K)
            
            # 3. 把识别出的噪音邻居聚合起来，形成最终的纯噪音向量
            delta_raw = (noise_weight.unsqueeze(-1) * specific_neighbors).sum(1)
            
            # 4. 施加全局度感知门控（整体交互越多，越容易跟风，去噪力度越大）
            norm_d = (deg / max_d).unsqueeze(-1)
            gate = self.psm_gate(norm_d)
            
            # 5. 生成扰动并做减法
            delta = gate * self.eps_psm * F.normalize(delta_raw, p=2, dim=-1)
            psmd = agg - delta
            
            return psmd

        # 用户的异质邻居是 item，物品的异质邻居是 user
        u_den = enhance(u_agg, self.user_noise_idx, self.user_degree, self.user_max_d, i_agg)
        i_den = enhance(i_agg, self.item_noise_idx, self.item_degree, self.item_max_d, u_agg)
        return u_den, i_den

    def lightgcn_forward(self, branch_type='main'):
        u_emb = self.user_embedding.weight
        i_emb = self.item_embedding.weight
        all_emb = torch.cat([u_emb, i_emb])
        
        layers = []
        perturb_layer = 0  # 只在第 1 层（index=0）扰动

        for layer_idx in range(self.n_layers):
            all_emb = torch.sparse.mm(self.Graph, all_emb)
            
            if layer_idx == perturb_layer:
                u_agg, i_agg = torch.split(all_emb, [self.dataset.num_users, self.dataset.num_items])
                if branch_type == 'scm':
                    u_enh, i_enh = self.scm_enhance(u_agg, i_agg)
                    all_emb = torch.cat([u_enh, i_enh])
                elif branch_type == 'psm':
                    u_enh, i_enh = self.psm_enhance(u_agg, i_agg)
                    all_emb = torch.cat([u_enh, i_enh])


            layers.append(all_emb)

        final = torch.stack(layers, dim=1).mean(dim=1)
        u_final, i_final = torch.split(final, [self.dataset.num_users, self.dataset.num_items])
        
        return u_final, i_final
    
    def forward(self, user, positive, negative):
        # 获取三个分支的嵌入和辅助损失
        u_main, i_main = self.lightgcn_forward(branch_type='main')
        u_scm, i_scm = self.lightgcn_forward(branch_type='scm')
        u_psm, i_psm = self.lightgcn_forward(branch_type='psm')

        # 提取当前 batch 的嵌入
        user_emb = u_main[user.long()]
        pos_emb = i_main[positive.long()]
        neg_emb = i_main[negative.long()]

        user_emb_dno = u_psm[user.long()]
        pos_emb_dno = i_psm[positive.long()]
        neg_emb_dno = i_psm[negative.long()]

        user_emb_deb = u_scm[user.long()]
        pos_emb_deb = i_scm[positive.long()]
        neg_emb_deb = i_scm[negative.long()]

        # 1. 三个分支的 BPR 损失
        loss_bpr_main = losses.get_bpr_loss(user_emb, pos_emb, neg_emb)
        loss_bpr_dno = losses.get_bpr_loss(user_emb_dno, pos_emb_dno, neg_emb_dno)
        loss_bpr_deb = losses.get_bpr_loss(user_emb_deb, pos_emb_deb, neg_emb_deb)

        # 2. 正则化损失
        ego_user_emb = self.user_embedding(user)
        ego_pos_emb = self.item_embedding(positive)
        ego_neg_emb = self.item_embedding(negative)
        reg_loss = losses.get_reg_loss(ego_user_emb, ego_pos_emb, ego_neg_emb)
        reg_loss = self.reg_lambda * reg_loss

        # 3. 对比损失 CL
        user_index = torch.unique(user)
        item_index = torch.unique(positive)

        u_cl1 = losses.get_InfoNCE_loss(u_main[user_index], u_scm[user_index], self.tau)
        u_cl2 = losses.get_InfoNCE_loss(u_main[user_index], u_psm[user_index], self.tau)
        i_cl1 = losses.get_InfoNCE_loss(i_main[item_index], i_scm[item_index], self.tau)
        i_cl2 = losses.get_InfoNCE_loss(i_main[item_index], i_psm[item_index], self.tau)
        ssl_loss = self.lambda_cl * (u_cl1 + u_cl2 + i_cl1 + i_cl2)


        # 返回损失列表（ID-GRec 要求返回 list）
        loss_list = [loss_bpr_main, loss_bpr_dno, loss_bpr_deb, reg_loss, ssl_loss]
        return loss_list

    def get_rating_for_test(self, user):
        # 测试时使用主干分支的嵌入
        u_main, i_main = self.lightgcn_forward(branch_type='main')
        user_embeddings = u_main[user.long()]
        rating = self.activation(torch.matmul(user_embeddings, i_main.t()))
        return rating
    
class Trainer():
    def __init__(self, args, config, dataset, device, logger):
        self.model = DGCL(config, dataset, device)
        self.args = args
        self.device = device
        self.config = config
        self.dataset = dataset
        self.logger = logger

    def train(self):
        trainer.universal_trainer(self.model, self.args, self.config, self.dataset, self.device, self.logger)