import torch
import torch.nn.functional as F
import numpy as np


def hierarchical_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type, alpha=0.5, temporal_unit=0):
    """
    TS2Vec Hierarchical Contrastive Loss with FoN
    
    Args:
        z1, z2: latent embeddings (B, T, C)
        cl1, cl2: cluster labels for z1, z2 (int 0 disables FoN weighting)
        cl_matrix: Anchor-to-Sample weight matrix (n_clusters, n_clusters)
        task_type: 'classification' or 'forecasting'
        alpha: weight of the instance-wise loss (1 - alpha for the temporal loss)
        temporal_unit: minimum unit of the temporal contrast
    """
    loss = torch.tensor(0., device=z1.device)
    d = 0
    
    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type)
            
        if d >= temporal_unit:
            if 1 - alpha != 0:
                loss += (1 - alpha) * temporal_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type)
        
        d += 1

        # Max pooling for hierarchical structure
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        
        # downsample the cluster labels in the same way
        if not isinstance(cl1, int):
            if cl1.dim() == 3:
                cl1 = cl1[:, 1::2, :]
            elif cl1.dim() == 2:
                cl1 = cl1[:, 1::2]
                
        if not isinstance(cl2, int):
            if cl2.dim() == 3:
                cl2 = cl2[:, 1::2, :]
            elif cl2.dim() == 2:
                cl2 = cl2[:, 1::2]
                
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type)
        d += 1
        
    return loss / d


def instance_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type):
    """
    Instance-wise Contrastive Loss with FoN
    
    z1, z2: (B, T, C); contrasts over a T x 2B x 2B similarity matrix
    """
    B, T = z1.size(0), z1.size(1)
    
    if B == 1:
        return z1.new_tensor(0.)
    
    z = torch.cat([z1, z2], dim=0)  # (2B, T, C)
    z = z.transpose(0, 1)  # (T, 2B, C)
    sim = torch.matmul(z, z.transpose(1, 2))  # (T, 2B, 2B)
    
    # FoN weighting: add log(weight) to the logits
    if not isinstance(cl1, int):
        weight = get_weight_instance(cl1, cl2, cl_matrix, z1.device)  # (T, 2B, 2B)
        sim = sim + torch.log(weight)
    
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # (T, 2B, 2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    # Positive pair loss
    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    
    return loss


def temporal_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type):
    """
    Temporal Contrastive Loss with FoN
    
    z1, z2: (B, T, C); contrasts over a B x 2T x 2T similarity matrix
    """
    B, T = z1.size(0), z1.size(1)
    
    if T == 1:
        return z1.new_tensor(0.)
    
    z = torch.cat([z1, z2], dim=1)  # (B, 2T, C)
    sim = torch.matmul(z, z.transpose(1, 2))  # (B, 2T, 2T)
    
    # FoN weighting (forecasting only)
    if not isinstance(cl1, int) and task_type != 'classification':
        weight = get_weight_temporal(cl1, cl2, cl_matrix, z1.device)  # (B, 2T, 2T)
        sim = sim + torch.log(weight)
    
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # (B, 2T, 2T-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    
    # Positive pair loss
    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    
    return loss


def get_weight_instance(cl1, cl2, cl_matrix, device):
    """
    FoN weights for the instance-wise loss.

    cl1, cl2: (B, T) or (B, T, 1)
    cl_matrix: (C, C) weight matrix

    Returns: (T, 2B, 2B) weight tensor
    """
    if cl1.dim() == 3:
        cl1 = cl1.squeeze(-1)  # (B, T)
    if cl2.dim() == 3:
        cl2 = cl2.squeeze(-1)  # (B, T)
    
    cl1 = torch.nan_to_num(cl1, nan=0.0).long()
    cl2 = torch.nan_to_num(cl2, nan=0.0).long()
    
    cl_cat = torch.cat([cl1, cl2], dim=0)  # (2B, T)
    cl_cat = cl_cat.transpose(0, 1)  # (T, 2B)
    
    T, B2 = cl_cat.shape
    
    if isinstance(cl_matrix, np.ndarray):
        cl_matrix = torch.from_numpy(cl_matrix).float().to(device)
    
    weights = cl_matrix[cl_cat]  # (T, 2B, C)
    
    weights = torch.stack([
        weights[t][:, cl_cat[t]] for t in range(T)
    ], dim=0)  # (T, 2B, 2B)
    
    return weights


def get_weight_temporal(cl1, cl2, cl_matrix, device):
    """
    FoN weights for the temporal loss.

    cl1, cl2: (B, T) or (B, T, 1)
    cl_matrix: (C, C) weight matrix

    Returns: (B, 2T, 2T) weight tensor
    """
    if cl1.dim() == 3:
        cl1 = cl1.squeeze(-1)  # (B, T)
    if cl2.dim() == 3:
        cl2 = cl2.squeeze(-1)  # (B, T)
    
    cl1 = torch.nan_to_num(cl1, nan=0.0).long()
    cl2 = torch.nan_to_num(cl2, nan=0.0).long()
    
    B, T = cl1.shape
    
    if isinstance(cl_matrix, np.ndarray):
        cl_matrix = torch.from_numpy(cl_matrix).float().to(device)
    
    # T x T weights from the labels of the first view, tiled to 2T x 2T (both views cover the same timestamps)
    weights_list = []
    for b in range(B):
        cl_b = cl1[b]  # (T,)
        w = cl_matrix[cl_b][:, cl_b]  # (T, T)
        w = w.repeat(2, 2)  # (2T, 2T)
        weights_list.append(w.unsqueeze(0))
    
    weights = torch.cat(weights_list, dim=0)  # (B, 2T, 2T)
    
    return weights


# ============ SoftCLT (Lee et al., ICLR 2024) soft contrastive losses, optionally combined with FoN ============
# Ported from https://github.com/seunghan96/softclt (softclt_ts2vec/models/soft_losses.py, timelags.py).
# FoN enters exactly as in the hard losses above: log(alpha) is added to the logits before the softmax.
# SoftCLT changes the target distribution (soft assignments); FoN changes the denominator weights.

def _dup_matrix(mat):
    mat0 = torch.tril(mat, diagonal=-1)[:, :-1]
    mat0 += torch.triu(mat, diagonal=1)[:, 1:]
    mat1 = torch.cat([mat0, mat], dim=1)
    mat2 = torch.cat([mat, mat0], dim=1)
    return mat1, mat2


def _timelag_sigmoid(T, sigma=1.0):
    dist = np.arange(T)
    dist = np.abs(dist - dist[:, np.newaxis])
    matrix = 2 / (1 + np.exp(dist * sigma))
    return np.where(matrix < 1e-6, 0, matrix)


def _inst_logits(z1, z2, cl1, cl2, cl_matrix):
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))         # T x 2B x 2B
    if not isinstance(cl1, int):
        sim = sim + torch.log(get_weight_instance(cl1, cl2, cl_matrix, z1.device))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    return -F.log_softmax(logits, dim=-1)


def _temp_logits(z1, z2, cl1, cl2, cl_matrix, task_type):
    z = torch.cat([z1, z2], dim=1)                   # B x 2T x C
    sim = torch.matmul(z, z.transpose(1, 2))
    if not isinstance(cl1, int) and task_type != 'classification':
        sim = sim + torch.log(get_weight_temporal(cl1, cl2, cl_matrix, z1.device))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    return -F.log_softmax(logits, dim=-1)


def hierarchical_soft_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type, soft_labels=None,
                                       tau_temp=0.0, lambda_=0.5, temporal_unit=0):
    """SoftCLT hierarchical loss (sigmoid time-lag, temporal hierarchy) with optional FoN weighting.

    soft_labels: (B, B) soft instance assignments for the batch, or None for the hard instance loss.
    tau_temp: > 0 enables soft temporal CL, 0 keeps the hard temporal loss.
    cl1/cl2 = 0 (int) disables FoN weighting.
    """
    B = z1.size(0)
    if soft_labels is not None:
        sl = soft_labels if torch.is_tensor(soft_labels) else torch.tensor(soft_labels)
        soft_L, soft_R = _dup_matrix(sl.to(z1.device, z1.dtype))
    loss = torch.tensor(0., device=z1.device)
    d = 0
    while z1.size(1) > 1:
        T = z1.size(1)
        if lambda_ != 0 and B > 1:
            lg = _inst_logits(z1, z2, cl1, cl2, cl_matrix)
            i = torch.arange(B, device=z1.device)
            if soft_labels is not None:
                inst = (torch.sum(lg[:, i] * soft_L) + torch.sum(lg[:, B + i] * soft_R)) / (2 * B * T)
            else:
                inst = (lg[:, i, B + i - 1].mean() + lg[:, B + i, i].mean()) / 2
            loss += lambda_ * inst
        if d >= temporal_unit and 1 - lambda_ != 0:
            lg = _temp_logits(z1, z2, cl1, cl2, cl_matrix, task_type)
            t = torch.arange(T, device=z1.device)
            if tau_temp > 0:
                tl = torch.tensor(_timelag_sigmoid(T, tau_temp * (2 ** d)), device=z1.device, dtype=z1.dtype)
                tl_L, tl_R = _dup_matrix(tl)
                temp = (torch.sum(lg[:, t] * tl_L) + torch.sum(lg[:, T + t] * tl_R)) / (2 * B * T)
            else:
                temp = (lg[:, t, T + t - 1].mean() + lg[:, T + t, t].mean()) / 2
            loss += (1 - lambda_) * temp
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        if not isinstance(cl1, int):
            cl1 = cl1[:, 1::2]
            cl2 = cl2[:, 1::2]
    if z1.size(1) == 1:
        if lambda_ != 0 and B > 1:
            lg = _inst_logits(z1, z2, cl1, cl2, cl_matrix)
            i = torch.arange(B, device=z1.device)
            if soft_labels is not None:
                inst = (torch.sum(lg[:, i] * soft_L) + torch.sum(lg[:, B + i] * soft_R)) / (2 * B)
            else:
                inst = (lg[:, i, B + i - 1].mean() + lg[:, B + i, i].mean()) / 2
            loss += lambda_ * inst
        d += 1
    return loss / d


# ============ HCL (Robinson et al., ICLR 2021) hard-negative weighting, optionally combined with FoN ============
# HCL reweights each negative u of an anchor by w_u = exp(beta*s_u) / mean_v exp(beta*s_v) (no debiasing,
# tau_plus = 0, not detached, as in the official implementation). In logit space this adds
# beta*s_u - log(mean_v exp(beta*s_v)) to every negative logit; the positive logit is unchanged.
# The weights come from the *current embeddings*, whereas FoN weights come from raw-data clusters.

def _hcl_shift(logits, pos_col, beta):
    """logits: (..., R, K) with the positive of row r at column pos_col[r]. Returns shifted logits."""
    K = logits.size(-1)
    pos_mask = torch.zeros(logits.shape[-2:], dtype=torch.bool, device=logits.device)
    pos_mask[torch.arange(pos_mask.size(0), device=logits.device), pos_col] = True
    neg = (beta * logits).masked_fill(pos_mask, float('-inf'))
    n_neg = K - 1
    log_mean = torch.logsumexp(neg, dim=-1, keepdim=True) - np.log(n_neg)
    shift = (beta * logits - log_mean).masked_fill(pos_mask, 0.0)
    return logits + shift


def _logits_no_diag(sim):
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    return logits


def hierarchical_hcl_contrastive_loss(z1, z2, cl1, cl2, cl_matrix, task_type, beta, alpha=0.5, temporal_unit=0):
    loss = torch.tensor(0., device=z1.device)
    d = 0

    def inst(z1, z2, cl1, cl2):
        B, T = z1.size(0), z1.size(1)
        if B == 1:
            return z1.new_tensor(0.)
        z = torch.cat([z1, z2], dim=0).transpose(0, 1)
        sim = torch.matmul(z, z.transpose(1, 2))
        if not isinstance(cl1, int):
            sim = sim + torch.log(get_weight_instance(cl1, cl2, cl_matrix, z1.device))
        logits = _logits_no_diag(sim)
        i = torch.arange(B, device=z1.device)
        pos_col = torch.cat([B + i - 1, i])
        logits = -F.log_softmax(_hcl_shift(logits, pos_col, beta), dim=-1)
        return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2

    def temp(z1, z2, cl1, cl2):
        B, T = z1.size(0), z1.size(1)
        if T == 1:
            return z1.new_tensor(0.)
        z = torch.cat([z1, z2], dim=1)
        sim = torch.matmul(z, z.transpose(1, 2))
        if not isinstance(cl1, int) and task_type != 'classification':
            sim = sim + torch.log(get_weight_temporal(cl1, cl2, cl_matrix, z1.device))
        logits = _logits_no_diag(sim)
        t = torch.arange(T, device=z1.device)
        pos_col = torch.cat([T + t - 1, t])
        logits = -F.log_softmax(_hcl_shift(logits, pos_col, beta), dim=-1)
        return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2

    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * inst(z1, z2, cl1, cl2)
        if d >= temporal_unit and 1 - alpha != 0:
            loss += (1 - alpha) * temp(z1, z2, cl1, cl2)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        if not isinstance(cl1, int):
            cl1 = cl1[:, 1::2]
            cl2 = cl2[:, 1::2]
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * inst(z1, z2, cl1, cl2)
        d += 1
    return loss / d
