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
        
        self.user_embedding = nn.Embedding(num_embeddings=self.dataset.num_users,
                                           embedding_dim=self.embedding_size)
        self.item_embedding = nn.Embedding(num_embeddings=self.dataset.num_items,
                                           embedding_dim=self.embedding_size)

        nn.init.xavier_uniform_(self.user_embedding.weight, gain=1)
        nn.init.xavier_uniform_(self.item_embedding.weight, gain=1)
        
        self.Graph = utility.utility_data.data_graph.sparse_adjacency_matrix(self.dataset)
        self.Graph = tools.convert_sp_mat_to_sp_tensor(self.Graph)
        self.Graph = self.Graph.coalesce().to(self.device)
        
        self.interaction_matrix = self.dataset.user_item_net.astype(np.float32)
        self.user_degree = self._get_degree(is_user=True)
        self.item_degree = self._get_degree(is_user=False)
        self.user_max_d = self.user_degree.max()
        self.item_max_d = self.item_degree.max()
        self.user_topk_idx, self.user_topk_w = self._precompute_similar(is_user=True)
        self.item_topk_idx, self.item_topk_w = self._precompute_similar(is_user=False)
        
        self.user_noise_idx = self._precompute_interacted_topk(is_user=True)
        self.item_noise_idx = self._precompute_interacted_topk(is_user=False)

        # SCM
        self.user_attn = nn.Linear(self.embedding_size, self.embedding_size)
        self.item_attn = nn.Linear(self.embedding_size, self.embedding_size)
        self.scm_gate = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())


        # PSM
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
        mat = self.interaction_matrix if is_user else self.interaction_matrix.T
        target_degree = self.item_degree.cpu().numpy() if is_user else self.user_degree.cpu().numpy()
        
        n = mat.shape[0]
        idx = np.zeros((n, self.K_psm), dtype=np.int64)
        
        for i in range(n):
            r = mat.getrow(i)
            if r.nnz == 0:
                continue
            interacted_ids = r.indices
            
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

        def enhance(agg, noise_idx, deg, max_d, heter_emb):
            specific_neighbors = heter_emb[noise_idx]
            
            q = self.psm_q(agg).unsqueeze(1)    # (N, 1, d)
            k = self.psm_k(specific_neighbors)  # (N, K, d)
            
            attn_score = (q * k).sum(-1) / np.sqrt(self.embedding_size)
            
            noise_weight = torch.sigmoid(attn_score) # (N, K)
            
            delta_raw = (noise_weight.unsqueeze(-1) * specific_neighbors).sum(1)
            
            norm_d = (deg / max_d).unsqueeze(-1)
            gate = self.psm_gate(norm_d)
            
            delta = gate * self.eps_psm * F.normalize(delta_raw, p=2, dim=-1)
            psmd = agg - delta
            
            return psmd

        u_den = enhance(u_agg, self.user_noise_idx, self.user_degree, self.user_max_d, i_agg)
        i_den = enhance(i_agg, self.item_noise_idx, self.item_degree, self.item_max_d, u_agg)
        return u_den, i_den

    def lightgcn_forward(self, branch_type='main'):
        u_emb = self.user_embedding.weight
        i_emb = self.item_embedding.weight
        all_emb = torch.cat([u_emb, i_emb])
        
        layers = []
        perturb_layer = 0  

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
        u_main, i_main = self.lightgcn_forward(branch_type='main')
        u_scm, i_scm = self.lightgcn_forward(branch_type='scm')
        u_psm, i_psm = self.lightgcn_forward(branch_type='psm')

        user_emb = u_main[user.long()]
        pos_emb = i_main[positive.long()]
        neg_emb = i_main[negative.long()]

        user_emb_dno = u_psm[user.long()]
        pos_emb_dno = i_psm[positive.long()]
        neg_emb_dno = i_psm[negative.long()]

        user_emb_deb = u_scm[user.long()]
        pos_emb_deb = i_scm[positive.long()]
        neg_emb_deb = i_scm[negative.long()]

        loss_bpr_main = losses.get_bpr_loss(user_emb, pos_emb, neg_emb)
        loss_bpr_dno = losses.get_bpr_loss(user_emb_dno, pos_emb_dno, neg_emb_dno)
        loss_bpr_deb = losses.get_bpr_loss(user_emb_deb, pos_emb_deb, neg_emb_deb)

        ego_user_emb = self.user_embedding(user)
        ego_pos_emb = self.item_embedding(positive)
        ego_neg_emb = self.item_embedding(negative)
        reg_loss = losses.get_reg_loss(ego_user_emb, ego_pos_emb, ego_neg_emb)
        reg_loss = self.reg_lambda * reg_loss

        user_index = torch.unique(user)
        item_index = torch.unique(positive)

        u_cl1 = losses.get_InfoNCE_loss(u_main[user_index], u_scm[user_index], self.tau)
        u_cl2 = losses.get_InfoNCE_loss(u_main[user_index], u_psm[user_index], self.tau)
        i_cl1 = losses.get_InfoNCE_loss(i_main[item_index], i_scm[item_index], self.tau)
        i_cl2 = losses.get_InfoNCE_loss(i_main[item_index], i_psm[item_index], self.tau)
        ssl_loss = self.lambda_cl * (u_cl1 + u_cl2 + i_cl1 + i_cl2)

        loss_list = [loss_bpr_main, loss_bpr_dno, loss_bpr_deb, reg_loss, ssl_loss]
        return loss_list

    def get_rating_for_test(self, user):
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
