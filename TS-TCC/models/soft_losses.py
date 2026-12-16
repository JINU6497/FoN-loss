"""SoftCLT losses for TS-TCC, ported verbatim from the official CA-TCC implementation
(external/softclt/softclt_catcc/models/{soft_losses,hard_losses,timelags}.py). Applied as an auxiliary loss on the
outputs of the three encoder blocks: loss += lambda_aux * sum_d [(1-lambda_) L_temp^d + lambda_ L_inst^d]."""
import numpy as np
import torch
import torch.nn.functional as F


def dup_matrix(mat):
    mat0 = torch.tril(mat, diagonal=-1)[:, :-1]
    mat0 += torch.triu(mat, diagonal=1)[:, 1:]
    return torch.cat([mat0, mat], dim=1), torch.cat([mat, mat0], dim=1)


def timelag_sigmoid(T, sigma=1):
    dist = np.arange(T)
    dist = np.abs(dist - dist[:, np.newaxis])
    matrix = 2 / (1 + np.exp(dist * sigma))
    return np.where(matrix < 1e-6, 0, matrix)


def inst_CL_soft(z1, z2, soft_labels_L, soft_labels_R):
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    i = torch.arange(B, device=z1.device)
    loss = torch.sum(logits[:, i] * soft_labels_L) + torch.sum(logits[:, B + i] * soft_labels_R)
    return loss / (2 * B * T)


def temp_CL_soft(z1, z2, timelag_L, timelag_R):
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    t = torch.arange(T, device=z1.device)
    loss = torch.sum(logits[:, t] * timelag_L) + torch.sum(logits[:, T + t] * timelag_R)
    return loss / (2 * B * T)


def inst_CL_hard(z1, z2):
    B, T = z1.size(0), z1.size(1)
    if B == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    i = torch.arange(B, device=z1.device)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def temp_CL_hard(z1, z2):
    B, T = z1.size(0), z1.size(1)
    if T == 1:
        return z1.new_tensor(0.)
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    t = torch.arange(T, device=z1.device)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def softclt_aux_loss(blocks1, blocks2, soft_labels, tau_temp, lambda_=0.5):
    """blocks*: list of the 3 encoder block outputs (B x C x L), as in CA-TCC base_Model.forward.
    They are transposed to B x L x C so that the temporal loss runs over time steps and the time-lag matrix
    (built from L, as in CA-TCC) matches; passing B x C x L directly (as the official code does) only works
    when C == L and otherwise fails with a shape mismatch."""
    if soft_labels is not None:
        sl_L, sl_R = dup_matrix(soft_labels)
    temporal = blocks1[0].new_tensor(0.); instance = blocks1[0].new_tensor(0.)
    for d, (a1, a2) in enumerate(zip(blocks1, blocks2)):
        a1, a2 = a1.transpose(1, 2), a2.transpose(1, 2)
        if tau_temp > 0:
            tl = torch.tensor(timelag_sigmoid(a1.shape[1], tau_temp * (2 ** d)), device=a1.device, dtype=a1.dtype)
            tl_L, tl_R = dup_matrix(tl)
            temporal = temporal + (1 - lambda_) * temp_CL_soft(a1, a2, tl_L, tl_R)
        else:
            temporal = temporal + (1 - lambda_) * temp_CL_hard(a1, a2)
        if soft_labels is not None:
            instance = instance + lambda_ * inst_CL_soft(a1, a2, sl_L, sl_R)
        else:
            instance = instance + lambda_ * inst_CL_hard(a1, a2)
    return temporal + instance
