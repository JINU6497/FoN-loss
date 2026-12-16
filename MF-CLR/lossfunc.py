import os

import torch
import torch.nn.functional as F


def get_cluster_weight_matrix(cl_query, cl_key, cl_matrix_tensor, domain='instance'):
    """FoN weights between query and key candidates, computed on the GPU."""
    if not torch.is_tensor(cl_matrix_tensor):
        cl_matrix_tensor = torch.from_numpy(cl_matrix_tensor).float().to(cl_query.device)
    
    if domain == 'instance':
        cl_query = cl_query.transpose(0, 1)
        cl_key = cl_key.transpose(0, 1)
        
        cl_q = cl_query.squeeze(-1).long()
        cl_k = cl_key.squeeze(-1).long()
        
        cl_q = torch.nan_to_num(cl_q, nan=0.0).long()
        cl_k = torch.nan_to_num(cl_k, nan=0.0).long()
        cl_q = torch.clamp(cl_q, 0, cl_matrix_tensor.shape[0] - 1)
        cl_k = torch.clamp(cl_k, 0, cl_matrix_tensor.shape[1] - 1)
        
        weights = cl_matrix_tensor[cl_q.unsqueeze(-1), cl_k.unsqueeze(-2)]
        return weights
    
    else:  # temporal
        cl_q = cl_query.squeeze(-1).long()
        cl_k = cl_key.squeeze(-1).long()
        
        cl_q = torch.nan_to_num(cl_q, nan=0.0).long()
        cl_k = torch.nan_to_num(cl_k, nan=0.0).long()
        cl_q = torch.clamp(cl_q, 0, cl_matrix_tensor.shape[0] - 1)
        cl_k = torch.clamp(cl_k, 0, cl_matrix_tensor.shape[1] - 1)
        
        weights = cl_matrix_tensor[cl_q.unsqueeze(-1), cl_k.unsqueeze(-2)]
        return weights


def combine_loss(z1, z2, f1, f2, cl1=None, cl2=None, cl_matrix=None, 
                 alpha=1, beta=1e-5, clustering=False, task_type='forecasting', verbose=False, soft_labels=None):
    """Combined loss function with clustering support"""
    loss = torch.tensor(0., device=z1.device)

    # Instance contrastive loss
    if alpha != 0:
        if soft_labels is not None:   # SoftCLT: soft instance assignments
            instance_loss = instance_contrastive_loss_soft(z1, z2, soft_labels)
        elif clustering and cl1 is not None and cl2 is not None and cl_matrix is not None:
            instance_loss = instance_contrastive_loss_with_clustering(
                z1, z2, cl1, cl2, cl_matrix, task_type
            )
        else:
            instance_loss = instance_contrastive_loss(z1, z2)
        loss += alpha * instance_loss
    
    # Temporal contrastive loss
    if 1 - alpha != 0:
        if clustering and cl1 is not None and cl2 is not None and cl_matrix is not None:
            temporal_loss = temporal_contrastive_loss_with_clustering(
                z1, z2, cl1, cl2, cl_matrix, task_type
            )
        else:
            temporal_loss = temporal_contrastive_loss(z1, z2)
        loss += (1 - alpha) * temporal_loss
    
    # Apply beta weighting
    if 1 - beta != 0:
        loss *= (1 - beta)
    
    # Feature contrastive loss (MFCLR_FEATURE_FON=0 computes this term without FoN weighting, for the ablation)
    if beta != 0:
        if clustering and cl1 is not None and cl2 is not None and cl_matrix is not None \
                and os.environ.get('MFCLR_FEATURE_FON', '1') != '0':
            feature_loss = feature_contrastive_loss_with_clustering(
                z1, z2, f1, f2, cl1, cl2, cl_matrix, task_type
            )
        else:
            feature_loss = feature_contrastive_loss_optimized(z1, z2, f1, f2)
        loss += beta * feature_loss
    
    return loss


def instance_contrastive_loss(z1, z2):
    """Instance contrastive loss"""
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))  # T x 2B x 2B
    
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def instance_contrastive_loss_soft(z1, z2, soft_labels):
    """SoftCLT instance loss (Lee et al., ICLR 2024; official TS2Vec form): one-hot target replaced by soft assignments."""
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    sl = soft_labels.to(z1.device, z1.dtype)
    m0 = torch.tril(sl, diagonal=-1)[:, :-1] + torch.triu(sl, diagonal=1)[:, 1:]
    soft_L, soft_R = torch.cat([m0, sl], dim=1), torch.cat([sl, m0], dim=1)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    i = torch.arange(B, device=z1.device)
    return (torch.sum(logits[:, i] * soft_L) + torch.sum(logits[:, B + i] * soft_R)) / (2 * B * T)


def instance_contrastive_loss_with_clustering(z1, z2, cl1, cl2, cl_matrix, task_type='forecasting'):
    """Instance contrastive loss with FoN weighting"""
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    
    z = torch.cat([z1, z2], dim=0)
    cl_cat = torch.cat([cl1, cl2], dim=0)
    z = z.transpose(0, 1)
    
    sim = torch.matmul(z, z.transpose(1, 2))
    
    # FoN weighting
    cl_weights = get_cluster_weight_matrix(cl_cat, cl_cat, cl_matrix, domain='instance')
    weighted_sim = sim + torch.log(cl_weights + 1e-8)
    
    logits = torch.tril(weighted_sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(weighted_sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def temporal_contrastive_loss(z1, z2):
    """Temporal contrastive loss"""
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2))
    
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss


def temporal_contrastive_loss_with_clustering(z1, z2, cl1, cl2, cl_matrix, task_type='forecasting'):
    """Temporal contrastive loss with FoN weighting"""
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    
    # classification: no FoN weighting in the temporal loss
    if task_type == 'classification':
        return temporal_contrastive_loss(z1, z2)
    
    z = torch.cat([z1, z2], dim=1)
    cl_cat = torch.cat([cl1, cl2], dim=1)
    
    sim = torch.matmul(z, z.transpose(1, 2))
    
    # FoN weighting
    cl_weights = get_cluster_weight_matrix(cl_cat, cl_cat, cl_matrix, domain='temporal')
    weighted_sim = sim + torch.log(cl_weights + 1e-8)
    
    logits = torch.tril(weighted_sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(weighted_sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss


def feature_contrastive_loss_optimized(z1, z2, f1, f2, delta=1, para="quad"):
    """Feature distance-matching loss of MF-CLR (vectorised)"""
    B = z1.size(0)
    device = z1.device
    
    # Flatten: (B, T, C) -> (B, T*C)
    z1_flat = z1.reshape(B, -1)
    z2_flat = z2.reshape(B, -1)
    f1_flat = f1.reshape(B, -1)
    f2_flat = f2.reshape(B, -1)
    
    # feature distances ||f1[i] - f2[j]||: (B, 1, D) - (1, B, D) -> (B, B, D) -> (B, B)
    f_diff = f1_flat.unsqueeze(1) - f2_flat.unsqueeze(0)  # B x B x D
    f_dist = torch.norm(f_diff, dim=-1)  # B x B
    
    max_featuredist = f_dist.max().clamp(min=1e-2)
    s_ij = 1 - f_dist / max_featuredist  # B x B
    
    # embedding distances ||z1[i] - z2[j]||
    z_diff = z1_flat.unsqueeze(1) - z2_flat.unsqueeze(0)  # B x B x D
    D_ij = torch.norm(z_diff, dim=-1)  # B x B
    
    if para == "quad":
        residual = (1 - s_ij) * delta - D_ij
        loss = (residual ** 2).mean()
        return loss
    
    elif para == "exp":
        t = 0.5
        residual = (1 - s_ij ** 2) * delta - D_ij
        exp_term = torch.exp((residual ** 2) / t)
        loss = t * torch.log(exp_term.mean())
        return loss


def feature_contrastive_loss_with_clustering(z1, z2, f1, f2, cl1, cl2, cl_matrix, 
                                              task_type='forecasting', delta=1, para="quad"):
    """Feature distance-matching loss of MF-CLR with FoN weighting (vectorised)"""
    B = z1.size(0)
    device = z1.device
    
    # Flatten
    z1_flat = z1.reshape(B, -1)
    z2_flat = z2.reshape(B, -1)
    f1_flat = f1.reshape(B, -1)
    f2_flat = f2.reshape(B, -1)
    
    # feature distances
    f_diff = f1_flat.unsqueeze(1) - f2_flat.unsqueeze(0)
    f_dist = torch.norm(f_diff, dim=-1)
    max_featuredist = f_dist.max().clamp(min=1e-2)
    s_ij = 1 - f_dist / max_featuredist
    
    # embedding distances
    z_diff = z1_flat.unsqueeze(1) - z2_flat.unsqueeze(0)
    D_ij = torch.norm(z_diff, dim=-1)
    
    # FoN weights (Eq. (9) of the paper): w_ii = 1 for the positive pair and w_ij = mean_t A[c_{i,t}, c_{j,t}]
    # for i != j, i.e. the Anchor-to-Sample weight averaged over aligned time steps (= A[c_i, c_j] when the
    # cluster index is constant over time, as in classification).
    C = cl_matrix.shape[0]
    c1 = torch.nan_to_num(cl1.squeeze(-1), nan=0.0).long().clamp(0, C - 1)   # (B, T)
    c2 = torch.nan_to_num(cl2.squeeze(-1), nan=0.0).long().clamp(0, C - 1)   # (B, T)
    T = min(c1.size(1), c2.size(1))
    weights = cl_matrix[c1[:, None, :T], c2[None, :, :T]].mean(dim=-1).clone()  # (B, B)
    weights.fill_diagonal_(1.0)
    if para == "quad":
        residual = (1 - s_ij) * delta - D_ij
        return (weights * (residual ** 2)).mean()
    t = 0.5
    residual = (1 - s_ij ** 2) * delta - D_ij
    return t * torch.log((weights * torch.exp((residual ** 2) / t)).mean())
    