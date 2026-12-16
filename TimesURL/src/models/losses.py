import torch
import torch.nn.functional as F


def _randperm(n, ref):
    return torch.randperm(n, device=ref.device)


def hierarchical_contrastive_loss(z1, z2, alpha=0.8, temporal_unit=0, temp=1.0):
    loss = torch.tensor(0., device=z1.device)
    d = 0

    while z1.size(1) > 1:

        if alpha != 0:
            if d == 0:
                loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)
            else:
                loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                if d == 0:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup(z1, z2, temp)
                else:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup(z1, z2, temp)
        d += 1

        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)
            d += 1
    return loss / d


def temporal_contrastive_loss_mixup(z1, z2, temp=1.0):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if T == 1:
        return z1.new_tensor(0.)

    perm1 = torch.randperm(T, device=z1.device)
    perm2 = torch.randperm(T, device=z1.device)
    uni_z1 = alpha * z1 + (1 - alpha) * z1[:, perm1, :]
    uni_z2 = beta * z2 + (1 - beta) * z2[:, perm2, :]


    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=1)

    sim = torch.matmul(z[:, : 2 * T, :], z.transpose(1, 2)) / temp  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    if T > 1500:
        z, sim = z.cpu(), sim.cpu()
        torch.cuda.empty_cache()

    logits = -F.log_softmax(logits, dim=-1)

    logits = logits[:, :2 * T, :(2 * T - 1)]

    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss


def instance_contrastive_loss_mixup(z1, z2, temp=1.0):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if B == 1:
        return z1.new_tensor(0.)

    perm1 = torch.randperm(B, device=z1.device)
    perm2 = torch.randperm(B, device=z1.device)
    uni_z1 = alpha * z1 + (1 - alpha) * z1[perm1, :, :]
    uni_z2 = beta * z2 + (1 - beta) * z2[perm2, :, :]

    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=0)
    z = z.transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z[:, : 2 * B, :], z.transpose(1, 2)) / temp  # T x 2B x 2B

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B  x (2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    logits = logits[:, :2 * B, :(2 * B - 1)]

    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss

def hierarchical_contrastive_loss_with_clustering(z1, z2, cl1, cl2, cl_matrix, alpha=0.8, temporal_unit=0, temp=1.0):
    """Hierarchical contrastive loss with FoN cluster weighting"""
    loss = torch.tensor(0., device=z1.device)
    d = 0
    
    while z1.size(1) > 1:
        if alpha != 0:
            if d == 0:
                loss += alpha * instance_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
            else:
                loss += alpha * instance_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                if d == 0:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
                else:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
        d += 1

        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        
        # Downsample cluster labels for hierarchical processing
        if cl1.size(1) > 1:
            cl1 = cl1[:, 1::2, :]  # Take every second element
        if cl2.size(1) > 1:
            cl2 = cl2[:, 1::2, :]

    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
            d += 1
    return loss / d


def temporal_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp=1.0):
    """Temporal contrastive loss with mixup and clustering"""
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if T == 1:
        return z1.new_tensor(0.)

    uni_z1 = alpha * z1 + (1 - alpha) * z1[:, _randperm(z1.shape[1], z1), :].view(z1.size())
    uni_z2 = beta * z2 + (1 - beta) * z2[:, _randperm(z1.shape[1], z1), :].view(z2.size())

    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=1)

    # Prepare cluster labels
    if cl1 is not None and cl2 is not None:
        cl_cat = torch.cat([cl1, cl2, cl1, cl2], dim=1)  # B x 4T x 1
    else:
        cl_cat = None

    sim = torch.matmul(z[:, : 2 * T, :], z.transpose(1, 2)) / temp  # B x 2T x 4T
    
    # Apply cluster weighting
    if cl_cat is not None and cl_matrix is not None:
        cl_weights = get_cluster_weight_matrix(cl_cat[:, :2*T], cl_cat, cl_matrix, 'temporal')
        sim = sim + torch.log(cl_weights + 1e-8)
    
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    if T > 1500:
        z, sim = z.cpu(), sim.cpu()
        torch.cuda.empty_cache()

    logits = -F.log_softmax(logits, dim=-1)

    logits = logits[:, :2 * T, :(2 * T - 1)]

    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss


def instance_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp=1.0):
    """Instance contrastive loss with mixup and clustering"""
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if B == 1:
        return z1.new_tensor(0.)

    uni_z1 = alpha * z1 + (1 - alpha) * z1[_randperm(z1.shape[0], z1), :, :].view(z1.size())
    uni_z2 = beta * z2 + (1 - beta) * z2[_randperm(z2.shape[0], z2), :, :].view(z2.size())

    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=0)
    
    # Prepare cluster labels
    if cl1 is not None and cl2 is not None:
        cl_cat = torch.cat([cl1, cl2, cl1, cl2], dim=0)  # 4B x T x 1
    else:
        cl_cat = None
    
    z = z.transpose(0, 1)  # T x 4B x C
    sim = torch.matmul(z[:, : 2 * B, :], z.transpose(1, 2)) / temp  # T x 2B x 4B

    # Apply cluster weighting
    if cl_cat is not None and cl_matrix is not None:
        cl_weights = get_cluster_weight_matrix(cl_cat[:2*B], cl_cat, cl_matrix, 'instance')
        sim = sim + torch.log(cl_weights + 1e-8)

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B x (4B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)

    logits = logits[:, :2 * B, :(2 * B - 1)]

    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss
    
def get_cluster_weight_matrix(cl_query, cl_key, cl_matrix_tensor, domain='instance'):
    """FoN weights between query and key candidates (universum candidates keep the labels of their anchors)."""
    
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
    
# ============ SoftCLT (Lee et al., ICLR 2024) for TimesURL ============
# Same hierarchy, temperature and universum (mixup) candidates as the TimesURL losses above. SoftCLT replaces the
# one-hot target over the ORIGINAL 2B-1 (instance) / 2T-1 (temporal) candidates with soft assignments; the
# synthesized universum candidates stay pure negatives (target 0) and only enter the softmax denominator.
import numpy as _np


def _dup_matrix(mat):
    mat0 = torch.tril(mat, diagonal=-1)[:, :-1]
    mat0 += torch.triu(mat, diagonal=1)[:, 1:]
    return torch.cat([mat0, mat], dim=1), torch.cat([mat, mat0], dim=1)


def _timelag_sigmoid(T, sigma=1.0):
    d = _np.arange(T); d = _np.abs(d - d[:, None])
    m = 2 / (1 + _np.exp(d * sigma))
    return _np.where(m < 1e-6, 0, m)


def instance_contrastive_loss_mixup_soft(z1, z2, soft_L, soft_R, temp=1.0, cl1=None, cl2=None, cl_matrix=None):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2; beta = 0.2
    if B == 1:
        return z1.new_tensor(0.)
    perm1 = torch.randperm(B, device=z1.device); perm2 = torch.randperm(B, device=z1.device)
    uni_z1 = alpha * z1 + (1 - alpha) * z1[perm1, :, :]
    uni_z2 = beta * z2 + (1 - beta) * z2[perm2, :, :]
    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=0).transpose(0, 1)
    sim = torch.matmul(z[:, : 2 * B, :], z.transpose(1, 2)) / temp
    if cl1 is not None and cl_matrix is not None:   # FoN + SoftCLT: same log A term as the FoN loss
        cl_cat = torch.cat([cl1, cl2, cl1, cl2], dim=0)
        sim = sim + torch.log(get_cluster_weight_matrix(cl_cat[:2 * B], cl_cat, cl_matrix, 'instance') + 1e-8)
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)[:, :2 * B, :(2 * B - 1)]
    i = torch.arange(B, device=z1.device)
    return (torch.sum(logits[:, i] * soft_L) + torch.sum(logits[:, B + i] * soft_R)) / (2 * B * T)


def temporal_contrastive_loss_mixup_soft(z1, z2, tl_L, tl_R, temp=1.0, cl1=None, cl2=None, cl_matrix=None):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2; beta = 0.2
    if T == 1:
        return z1.new_tensor(0.)
    perm1 = torch.randperm(T, device=z1.device); perm2 = torch.randperm(T, device=z1.device)
    uni_z1 = alpha * z1 + (1 - alpha) * z1[:, perm1, :]
    uni_z2 = beta * z2 + (1 - beta) * z2[:, perm2, :]
    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=1)
    sim = torch.matmul(z[:, : 2 * T, :], z.transpose(1, 2)) / temp
    if cl1 is not None and cl_matrix is not None:   # FoN + SoftCLT
        cl_cat = torch.cat([cl1, cl2, cl1, cl2], dim=1)
        sim = sim + torch.log(get_cluster_weight_matrix(cl_cat[:, :2 * T], cl_cat, cl_matrix, 'temporal') + 1e-8)
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)[:, :2 * T, :(2 * T - 1)]
    t = torch.arange(T, device=z1.device)
    return (torch.sum(logits[:, t] * tl_L) + torch.sum(logits[:, T + t] * tl_R)) / (2 * B * T)


def hierarchical_soft_contrastive_loss(z1, z2, soft_labels=None, tau_temp=0.0, alpha=0.8, temporal_unit=0, temp=1.0,
                                       cl1=None, cl2=None, cl_matrix=None):
    """soft_labels: (B, B) soft instance assignments or None (hard instance loss); tau_temp > 0: soft temporal loss.
    cl1/cl2/cl_matrix: add the FoN log A term to every logit; None keeps plain SoftCLT."""
    fon = cl1 is not None and cl_matrix is not None
    if soft_labels is not None:
        soft_L, soft_R = _dup_matrix(soft_labels.to(z1.device, z1.dtype))

    def inst(z1, z2, cl1, cl2):
        if soft_labels is not None:
            return instance_contrastive_loss_mixup_soft(z1, z2, soft_L, soft_R, temp, cl1, cl2, cl_matrix)
        if fon:
            return instance_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
        return instance_contrastive_loss_mixup(z1, z2, temp)

    loss = torch.tensor(0., device=z1.device); d = 0
    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * inst(z1, z2, cl1, cl2)
        if d >= temporal_unit and 1 - alpha != 0:
            if tau_temp > 0:
                T = z1.size(1)
                tl = torch.tensor(_timelag_sigmoid(T, tau_temp * (2 ** d)), device=z1.device, dtype=z1.dtype)
                tl_L, tl_R = _dup_matrix(tl)
                loss += (1 - alpha) * temporal_contrastive_loss_mixup_soft(z1, z2, tl_L, tl_R, temp, cl1, cl2, cl_matrix)
            elif fon:
                loss += (1 - alpha) * temporal_contrastive_loss_mixup_with_clustering(z1, z2, cl1, cl2, cl_matrix, temp)
            else:
                loss += (1 - alpha) * temporal_contrastive_loss_mixup(z1, z2, temp)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        if fon:   # same label downsampling as hierarchical_contrastive_loss_with_clustering
            if cl1.size(1) > 1:
                cl1 = cl1[:, 1::2, :]
            if cl2.size(1) > 1:
                cl2 = cl2[:, 1::2, :]
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * inst(z1, z2, cl1, cl2)
            d += 1
    return loss / d
