import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

import utility.utility_data.data_graph
import utility.utility_function.losses as losses
import utility.utility_function.tools as tools
import utility.utility_train.trainer as trainer


class MonotonicGate(nn.Module):

    def __init__(self):
        super().__init__()
        linear = nn.Linear(1, 1)
        slope = linear.weight.detach().abs().clamp_min(1e-4)
        self.raw_slope = nn.Parameter(torch.log(torch.expm1(slope)))
        self.bias = nn.Parameter(linear.bias.detach().clone())

    def forward(self, degree):
        slope = F.softplus(self.raw_slope)
        return torch.sigmoid(F.linear(degree, slope, self.bias))


class DGCL(nn.Module):

    def __init__(self, config, dataset, device):
        super().__init__()
        self.dataset = dataset
        self.device = device
        self.num_users = dataset.num_users
        self.num_items = dataset.num_items

        self.embedding_size = int(config['embedding_size'])
        self.n_layers = int(config['GCN_layer'])
        self.k_scm = int(config['K_scm'])
        self.k_psm = int(config['K_psm'])
        self.lambda_prior = float(config['lambda_prior'])
        self.eps_scm = float(config['eps_scm'])
        self.eps_psm = float(config['eps_psm'])
        self.lambda_cl = float(config['ssl_lambda'])
        self.tau = float(config['temperature'])
        self.reg_lambda = float(config['reg_lambda'])

        self.user_embedding = nn.Embedding(self.num_users, self.embedding_size)
        self.item_embedding = nn.Embedding(self.num_items, self.embedding_size)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        graph = utility.utility_data.data_graph.sparse_adjacency_matrix(dataset)
        self.graph = tools.convert_sp_mat_to_sp_tensor(graph).coalesce().to(device)

        # The two fixed candidate sets are extracted once before training.
        self.interactions = dataset.user_item_net.astype(np.float32)
        self.user_degree = self._degree(is_user=True)
        self.item_degree = self._degree(is_user=False)
        self.user_max_degree = self.user_degree.max()
        self.item_max_degree = self.item_degree.max()

        self.user_scm_idx, self.user_scm_prior = self._scm_candidates(is_user=True)
        self.item_scm_idx, self.item_scm_prior = self._scm_candidates(is_user=False)
        self.user_psm_idx = self._psm_candidates(is_user=True)
        self.item_psm_idx = self._psm_candidates(is_user=False)

        # SCM uses one shared projection for query and key on each node side.
        self.user_scm_projection = nn.Linear(self.embedding_size, self.embedding_size)
        self.item_scm_projection = nn.Linear(self.embedding_size, self.embedding_size)
        self.scm_gate = MonotonicGate()

        # PSM query/key projections are shared by the user and item sides.
        self.psm_query = nn.Linear(self.embedding_size, self.embedding_size)
        self.psm_key = nn.Linear(self.embedding_size, self.embedding_size)
        self.psm_gate = MonotonicGate()

    @staticmethod
    def _normalize_degree(degree, max_degree):
        """Logarithmic degree normalization in [0, 1]."""
        denominator = torch.log1p(max_degree).clamp_min(1e-12)
        return (torch.log1p(degree) / denominator).clamp(0.0, 1.0).unsqueeze(-1)

    def _degree(self, is_user):
        axis = 1 if is_user else 0
        degree = np.asarray(self.interactions.sum(axis=axis)).reshape(-1)
        return torch.as_tensor(degree, dtype=torch.float32, device=self.device)

    def _scm_candidates(self, is_user):
        """Precompute top-k homogeneous neighbors and structural priors."""
        matrix = self.interactions
        co_occurrence = matrix @ matrix.T if is_user else matrix.T @ matrix
        degree = np.asarray(co_occurrence.sum(axis=1)).reshape(-1)
        inv_sqrt_degree = np.power(degree + 1e-8, -0.5)
        normalization = sp.diags(inv_sqrt_degree)
        similarity = (normalization @ co_occurrence @ normalization).tocsr()
        similarity.setdiag(0)

        node_count = self.num_users if is_user else self.num_items
        indices = np.zeros((node_count, self.k_scm), dtype=np.int64)
        priors = np.zeros((node_count, self.k_scm), dtype=np.float32)

        for node in range(node_count):
            row = similarity.getrow(node)
            if row.nnz == 0:
                continue
            order = np.argsort(row.data)[::-1][:self.k_scm]
            size = len(order)
            indices[node, :size] = row.indices[order]
            priors[node, :size] = row.data[order]

        return (
            torch.as_tensor(indices, dtype=torch.long, device=self.device),
            torch.as_tensor(priors, dtype=torch.float32, device=self.device),
        )

    def _psm_candidates(self, is_user):
        """Precompute the highest-degree interacted heterogeneous neighbors."""
        matrix = self.interactions if is_user else self.interactions.T
        neighbor_degree = self.item_degree if is_user else self.user_degree
        neighbor_degree = neighbor_degree.detach().cpu().numpy()
        indices = np.zeros((matrix.shape[0], self.k_psm), dtype=np.int64)

        for node in range(matrix.shape[0]):
            interacted = matrix.getrow(node).indices
            if interacted.size == 0:
                continue
            order = np.argsort(neighbor_degree[interacted])[::-1][:self.k_psm]
            selected = interacted[order]
            indices[node, :len(selected)] = selected

        return torch.as_tensor(indices, dtype=torch.long, device=self.device)

    def _scm_enhance(self, user_embedding, item_embedding):
        def enhance(embedding, projection, indices, prior, degree, max_degree):
            neighbors = embedding[indices]
            query = projection(embedding).unsqueeze(1)
            key = projection(neighbors)
            score = (query * key).sum(dim=-1) / math.sqrt(self.embedding_size)
            attention = F.softmax(score + self.lambda_prior * prior, dim=-1)
            collaborative_signal = (attention.unsqueeze(-1) * neighbors).sum(dim=1)

            normalized_degree = self._normalize_degree(degree, max_degree)
            gate = self.scm_gate(1.0 - normalized_degree)
            perturbation = gate * self.eps_scm * F.normalize(
                collaborative_signal, p=2, dim=-1
            )
            return embedding + perturbation

        user_enhanced = enhance(
            user_embedding,
            self.user_scm_projection,
            self.user_scm_idx,
            self.user_scm_prior,
            self.user_degree,
            self.user_max_degree,
        )
        item_enhanced = enhance(
            item_embedding,
            self.item_scm_projection,
            self.item_scm_idx,
            self.item_scm_prior,
            self.item_degree,
            self.item_max_degree,
        )
        return user_enhanced, item_enhanced

    def _psm_enhance(self, user_embedding, item_embedding):
        def enhance(embedding, indices, degree, max_degree, neighbor_embedding):
            neighbors = neighbor_embedding[indices]
            query = self.psm_query(embedding).unsqueeze(1)
            key = self.psm_key(neighbors)
            score = (query * key).sum(dim=-1) / math.sqrt(self.embedding_size)
            noise_weight = torch.sigmoid(score)
            popularity_signal = (noise_weight.unsqueeze(-1) * neighbors).sum(dim=1)

            normalized_degree = self._normalize_degree(degree, max_degree)
            gate = self.psm_gate(normalized_degree)
            perturbation = gate * self.eps_psm * F.normalize(
                popularity_signal, p=2, dim=-1
            )
            return embedding - perturbation

        user_enhanced = enhance(
            user_embedding,
            self.user_psm_idx,
            self.user_degree,
            self.user_max_degree,
            item_embedding,
        )
        item_enhanced = enhance(
            item_embedding,
            self.item_psm_idx,
            self.item_degree,
            self.item_max_degree,
            user_embedding,
        )
        return user_enhanced, item_enhanced

    def propagate(self, view='main'):
        all_embedding = torch.cat(
            (self.user_embedding.weight, self.item_embedding.weight), dim=0
        )
        layer_embeddings = []

        for layer in range(self.n_layers):
            all_embedding = torch.sparse.mm(self.graph, all_embedding)

            if layer == 0 and view != 'main':
                user_embedding, item_embedding = torch.split(
                    all_embedding, (self.num_users, self.num_items), dim=0
                )
                if view == 'scm':
                    user_embedding, item_embedding = self._scm_enhance(
                        user_embedding, item_embedding
                    )
                elif view == 'psm':
                    user_embedding, item_embedding = self._psm_enhance(
                        user_embedding, item_embedding
                    )
                else:
                    raise ValueError("view must be 'main', 'psm', or 'scm'")
                all_embedding = torch.cat((user_embedding, item_embedding), dim=0)

            layer_embeddings.append(all_embedding)

        final_embedding = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        return torch.split(final_embedding, (self.num_users, self.num_items), dim=0)

    @staticmethod
    def _bpr(view, user, positive, negative):
        user_embedding, item_embedding = view
        return losses.get_bpr_loss(
            user_embedding[user], item_embedding[positive], item_embedding[negative]
        )

    def forward(self, user, positive, negative):
        user = user.long()
        positive = positive.long()
        negative = negative.long()

        main_view = self.propagate('main')
        scm_view = self.propagate('scm')
        psm_view = self.propagate('psm')

        main_bpr = self._bpr(main_view, user, positive, negative)
        psm_bpr = self._bpr(psm_view, user, positive, negative)
        scm_bpr = self._bpr(scm_view, user, positive, negative)

        regularization = self.reg_lambda * losses.get_reg_loss(
            self.user_embedding(user),
            self.item_embedding(positive),
            self.item_embedding(negative),
        )

        unique_users = torch.unique(user)
        unique_items = torch.unique(positive)
        user_cl = losses.get_InfoNCE_loss(
            main_view[0][unique_users], scm_view[0][unique_users], self.tau
        ) + losses.get_InfoNCE_loss(
            main_view[0][unique_users], psm_view[0][unique_users], self.tau
        )
        item_cl = losses.get_InfoNCE_loss(
            main_view[1][unique_items], scm_view[1][unique_items], self.tau
        ) + losses.get_InfoNCE_loss(
            main_view[1][unique_items], psm_view[1][unique_items], self.tau
        )
        contrastive = self.lambda_cl * (user_cl + item_cl)

        return [main_bpr, psm_bpr, scm_bpr, regularization, contrastive]

    def get_rating_for_test(self, user):
        user_embedding, item_embedding = self.propagate('main')
        scores = user_embedding[user.long()] @ item_embedding.t()
        return torch.sigmoid(scores)


class Trainer:
    def __init__(self, args, config, dataset, device, logger):
        self.model = DGCL(config, dataset, device)
        self.args = args
        self.config = config
        self.dataset = dataset
        self.device = device
        self.logger = logger

    def train(self):
        trainer.universal_trainer(
            self.model,
            self.args,
            self.config,
            self.dataset,
            self.device,
            self.logger,
        )
