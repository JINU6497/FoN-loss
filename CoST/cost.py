import os
import math, random, copy
from typing import Union, Callable, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft
from torch.utils.data import TensorDataset, DataLoader, Dataset

import numpy as np
from einops import rearrange

from models.encoder import CoSTEncoder
from utils import split_with_nan, centerize_vary_length_series, torch_pad_nan


# SoftCLT for CoST (used only for the comparison in the response to the reviewers). CoST has no temporal
# contrastive term, so the soft temporal contrastive loss of SoftCLT (Lee et al., 2024; timelag-sigmoid soft targets,
# hierarchical as in its TS2Vec version) is added as an auxiliary loss on the timestamp-level trend representations of
# the two views. It is enabled only when COST_SOFT_TT > 0 (tau_temp), with weight COST_SOFT_W (default 0.5).
_COST_SOFT_TT = float(os.environ.get('COST_SOFT_TT', 0) or 0)
_COST_SOFT_W = float(os.environ.get('COST_SOFT_W', 0.5))


def _soft_timelag(T, sigma, device):
    dist = np.abs(np.arange(T) - np.arange(T)[:, None])
    m = 2 / (1 + np.exp(dist * sigma))
    m = torch.tensor(np.where(m < 1e-6, 0, m), dtype=torch.float32, device=device)
    m0 = torch.tril(m, diagonal=-1)[:, :-1] + torch.triu(m, diagonal=1)[:, 1:]
    return torch.cat([m0, m], dim=1), torch.cat([m, m0], dim=1)


def _soft_temporal_loss(z1, z2, tau_temp):
    loss, d = z1.new_tensor(0.), 0
    while z1.size(1) > 1:
        B, T = z1.size(0), z1.size(1)
        L, R = _soft_timelag(T, tau_temp, z1.device)
        z = torch.cat([z1, z2], dim=1)
        sim = torch.matmul(z, z.transpose(1, 2))
        logits = torch.tril(sim, diagonal=-1)[:, :, :-1] + torch.triu(sim, diagonal=1)[:, :, 1:]
        logits = -F.log_softmax(logits, dim=-1)
        t = torch.arange(T, device=z1.device)
        loss = loss + (torch.sum(logits[:, t] * L) + torch.sum(logits[:, T + t] * R)) / (2 * B * T)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    return loss / max(d, 1)


class PretrainDataset(Dataset):

    def __init__(self,
                 data,
                 loss_weight_matrix,
                 clustering,
                 sigma,
                 p=0.5,
                 multiplier=10):
        super().__init__()
        self.clustering = clustering
        if clustering:
            self.data = data[:, :, :-1]
            self.cluster_labels = data[:, :, -1].unsqueeze(dim=2)
            self.loss_weight_matrix = loss_weight_matrix
        else:
            self.data = data
            self.cluster_labels = 0
            self.loss_weight_matrix = 0
            
        self.p = p
        self.sigma = sigma
        self.multiplier = multiplier
        self.N, self.T, self.D = self.data.shape

    def __getitem__(self, item):
        ts = self.data[item % self.N]
        
        if self.clustering:
            loss_weight_matrix = self.loss_weight_matrix
            cluster_labels = self.cluster_labels[item % self.N]
        else:
            loss_weight_matrix = 0
            cluster_labels = 0

        return self.transform(ts), self.transform(ts), cluster_labels, loss_weight_matrix

    def __len__(self):
        return self.data.size(0) * self.multiplier

    def transform(self, x):
        return self.jitter(self.shift(self.scale(x)))

    def jitter(self, x):
        if random.random() > self.p:
            return x
        return x + (torch.randn(x.shape) * self.sigma)

    def scale(self, x):
        if random.random() > self.p:
            return x
        return x * (torch.randn(x.size(-1)) * self.sigma + 1)

    def shift(self, x):
        if random.random() > self.p:
            return x
        return x + (torch.randn(x.size(-1)) * self.sigma)


class CoSTModel(nn.Module):
    def __init__(self,
                 encoder_q: nn.Module, encoder_k: nn.Module,
                 kernels: List[int],
                 device: Optional[str] = 'cuda',
                 dim: Optional[int] = 128,
                 alpha: Optional[float] = 0.05,
                 K: Optional[int] = 65536,
                 m: Optional[float] = 0.999,
                 T: Optional[float] = 0.07,
                 clustering=0):
        super().__init__()
        
        self.K = K
        self.m = m
        self.T = T
        self.device = device
        self.kernels = kernels
        self.alpha = alpha
        self.clustering = clustering

        self.encoder_q = encoder_q
        self.encoder_k = encoder_k

        self.head_q = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.head_k = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
            
        self.register_buffer('queue', F.normalize(torch.randn(dim, K), dim=0))
        self.register_buffer('cluster_queue', torch.full((1, K), -1, dtype=torch.long))
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    def compute_loss(self, q, k, k_negs, cluster_negs, cluster_labels, loss_weight_matrix, clustering):
        """
        Momentum contrastive trend loss with FoN weighting.

        FoN = -log[ exp(s_pos/tau) / (exp(s_pos/tau) + sum_neg alpha * exp(s_neg/tau)) ],
        implemented by adding log(alpha) to the negative logits. The queue keys keep their cluster indices.
        """
        # Positive logits: (B, 1)
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        # Negative logits: (B, K)
        l_neg = torch.einsum('nc,ck->nk', [q, k_negs])
        
        # Temperature scaling
        l_pos = l_pos / self.T
        l_neg = l_neg / self.T
        
        # FoN weighting, once the queue is filled with keys that carry cluster indices
        if clustering != 0 and cluster_negs[0, -1].item() != -1:
            cluster_labels_int = torch.nan_to_num(cluster_labels, nan=0.0).long().squeeze(-1)  # (B,)
            cluster_negs_int = cluster_negs.squeeze(0).long()  # (K,)
            weight_matrix = loss_weight_matrix[0]  # (C, C)
            
            cluster_dist_total = weight_matrix[cluster_labels_int][:, cluster_negs_int]  # (B, K)
            # keep the logits in float32 (the weight matrix arrives as float64)
            cluster_dist_total = cluster_dist_total.to(l_neg.dtype)
            
            # log(alpha * exp(s/tau)) = log(alpha) + s/tau
            l_neg = l_neg + torch.log(cluster_dist_total)
        
        # (B, 1+K) logits; the positive is at index 0
        logits = torch.cat([l_pos, l_neg], dim=1)
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)
        
        return loss

    def convert_coeff(self, x, eps=1e-6):
        amp = torch.sqrt((x.real + eps).pow(2) + (x.imag + eps).pow(2))
        phase = torch.atan2(x.imag, x.real + eps)
        return amp, phase

    def instance_contrastive_loss(self, z1, z2, cluster_labels, loss_weight_matrix, clustering):
        """
        Instance-wise contrastive loss of the seasonal component with FoN weighting.
        """
        B, T_len = z1.size(0), z1.size(1)
        z = torch.cat([z1, z2], dim=0)  # (2B, T, C)
        z = z.transpose(0, 1)  # (T, 2B, C)
        sim = torch.matmul(z, z.transpose(1, 2))  # (T, 2B, 2B)
        
        # FoN weighting
        if clustering != 0:
            cluster_labels_int = cluster_labels.squeeze(-1).long()  # (B,)
            weight_matrix = loss_weight_matrix[0]  # (C, C)
            
            # cluster_dist_total[i, j] = weight_matrix[cluster_i, cluster_j]
            cluster_dist_total = weight_matrix[cluster_labels_int][:, cluster_labels_int]  # (B, B)
            # keep the logits in float32 (the weight matrix arrives as float64)
            cluster_dist_total = cluster_dist_total.to(sim.dtype)
            
            # the same weights for both views, broadcast over T
            weight = cluster_dist_total.repeat(2, 2)  # (2B, 2B)
            weight = weight.unsqueeze(0)  # (1, 2B, 2B)
            
            sim = sim + torch.log(weight)
        
        # remove the diagonal
        logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # (T, 2B, 2B-1)
        logits += torch.triu(sim, diagonal=1)[:, :, 1:]
        logits = -F.log_softmax(logits, dim=-1)
        
        # positive pairs
        i = torch.arange(B, device=z1.device)
        loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
        
        return loss

    def forward(self, x_q, x_k, cluster_labels, loss_weight_matrix, clustering):
        # Query features
        rand_idx = np.random.randint(0, x_q.shape[1])
        q_t, q_s = self.encoder_q(x_q)
        q_t_seq = q_t
        
        if q_t is not None:
            q_t = F.normalize(self.head_q(q_t[:, rand_idx]), dim=-1)
            
        # Cluster labels at random timestamp
        if clustering != 0:
            cluster_labels = cluster_labels[:, rand_idx, :]
            # NaN-padded timestamps carry NaN labels, which would give out-of-bounds indices
            cluster_labels = torch.nan_to_num(cluster_labels, nan=0.0)

        # Key features (no gradient)
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k_t, k_s = self.encoder_k(x_k)
            if k_t is not None:
                k_t = F.normalize(self.head_k(k_t[:, rand_idx]), dim=-1)
        
        # Trend contrastive loss with FoN
        loss = self.compute_loss(
            q_t, k_t, 
            self.queue.clone(),
            self.cluster_queue.clone(),
            cluster_labels, 
            loss_weight_matrix, 
            clustering
        )
        
        # Update queues
        self._dequeue_and_enqueue(k_t)
        self._dequeue_and_enqueue_cluster(cluster_labels)
        
        # Seasonal contrastive loss with FoN
        q_s = F.normalize(q_s, dim=-1)
        k_t_seq, k_s = self.encoder_q(x_k)
        k_s = F.normalize(k_s, dim=-1)

        q_s_freq = fft.rfft(q_s, dim=1)
        k_s_freq = fft.rfft(k_s, dim=1)
        q_s_amp, q_s_phase = self.convert_coeff(q_s_freq)
        k_s_amp, k_s_phase = self.convert_coeff(k_s_freq)

        seasonal_loss = (
            self.instance_contrastive_loss(q_s_amp, k_s_amp, cluster_labels, loss_weight_matrix, clustering) +
            self.instance_contrastive_loss(q_s_phase, k_s_phase, cluster_labels, loss_weight_matrix, clustering)
        )

        loss += self.alpha * (seasonal_loss / 2)
        if _COST_SOFT_TT > 0 and q_t_seq is not None:
            loss = loss + _COST_SOFT_W * _soft_temporal_loss(q_t_seq, k_t_seq, _COST_SOFT_TT)
        
        return loss

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1 - self.m)
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        assert self.K % batch_size == 0
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K

    @torch.no_grad()
    def _dequeue_and_enqueue_cluster(self, cluster_labels):
        batch_size = cluster_labels.shape[0]
        ptr = int(self.queue_ptr)
        
        assert self.K % batch_size == 0
        # cluster_labels: (B, 1) or (B,) -> (1, B)
        if cluster_labels.dim() == 2:
            self.cluster_queue[:, ptr:ptr + batch_size] = cluster_labels.squeeze(-1).T
        else:
            self.cluster_queue[:, ptr:ptr + batch_size] = cluster_labels.unsqueeze(0)
        
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr


class CoST:
    def __init__(self,
                 clustering: int,
                 loss_weight_matrix,
                 input_dims: int,
                 kernels: List[int],
                 alpha: float,
                 max_train_length: int,
                 output_dims: int = 320,
                 hidden_dims: int = 64,
                 depth: int = 10,
                 device: str = 'cuda',
                 lr: float = 0.001,
                 batch_size: int = 16,
                 after_iter_callback: Union[Callable, None] = None,
                 after_epoch_callback: Union[Callable, None] = None):

        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.clustering = clustering
        self.loss_weight_matrix = loss_weight_matrix
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.max_train_length = max_train_length

        if kernels is None:
            kernels = []

        self.net = CoSTEncoder(
            input_dims=input_dims, 
            output_dims=output_dims,
            kernels=kernels,
            length=max_train_length,
            hidden_dims=hidden_dims, 
            depth=depth,
        ).to(self.device)

        self.cost = CoSTModel(
            self.net,
            copy.deepcopy(self.net),
            kernels=kernels,
            dim=self.net.component_dims,
            alpha=alpha,
            K=256,
            device=self.device,
            clustering=self.clustering
        ).to(self.device)

        self.after_iter_callback = after_iter_callback
        self.after_epoch_callback = after_epoch_callback
        
        self.n_epochs = 0
        self.n_iters = 0

    def fit(self, train_data, n_epochs=None, n_iters=None, verbose=False):
        assert train_data.ndim == 3

        if n_iters is None and n_epochs is None:
            n_iters = 200 if train_data.size <= 100000 else 600

        if self.max_train_length is not None:
            sections = train_data.shape[1] // self.max_train_length
            if sections >= 2:
                train_data = np.concatenate(split_with_nan(train_data, sections, axis=1), axis=0)

        temporal_missing = np.isnan(train_data).all(axis=-1).any(axis=0)
        if temporal_missing[0] or temporal_missing[-1]:
            train_data = centerize_vary_length_series(train_data)
                
        train_data = train_data[~np.isnan(train_data).all(axis=2).all(axis=1)]

        multiplier = 1 if train_data.shape[0] >= self.batch_size else math.ceil(self.batch_size / train_data.shape[0])
        train_dataset = PretrainDataset(
            torch.from_numpy(train_data).to(torch.float), 
            sigma=0.5, 
            multiplier=multiplier, 
            clustering=self.clustering, 
            loss_weight_matrix=self.loss_weight_matrix
        )
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=min(self.batch_size, len(train_dataset)), 
            shuffle=True, 
            drop_last=True, 
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )
        
        optimizer = torch.optim.SGD(
            [p for p in self.cost.parameters() if p.requires_grad],
            lr=self.lr,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        loss_log = []
        
        while True:
            if n_epochs is not None and self.n_epochs >= n_epochs:
                break
            
            cum_loss = 0
            n_epoch_iters = 0
            interrupted = False
            
            for batch in train_loader:
                if n_iters is not None and self.n_iters >= n_iters:
                    interrupted = True
                    break

                x_q, x_k, cluster_labels, loss_weight_matrix = [x.to(self.device, non_blocking=True) for x in batch]
                
                if self.max_train_length is not None and x_q.size(1) > self.max_train_length:
                    window_offset = np.random.randint(x_q.size(1) - self.max_train_length + 1)
                    x_q = x_q[:, window_offset:window_offset + self.max_train_length]
                    x_k = x_k[:, window_offset:window_offset + self.max_train_length]
                    if self.clustering != 0:
                        cluster_labels = cluster_labels[:, window_offset:window_offset + self.max_train_length]
                
                optimizer.zero_grad()
                loss = self.cost(x_q, x_k, cluster_labels, loss_weight_matrix, self.clustering)
                loss.backward()
                optimizer.step()

                cum_loss += loss.item()
                n_epoch_iters += 1
                self.n_iters += 1
                
                if self.after_iter_callback is not None:
                    self.after_iter_callback(self, loss.item())

                if n_iters is not None:
                    adjust_learning_rate(optimizer, self.lr, self.n_iters, n_iters)
            
            if interrupted:
                break
            
            cum_loss /= n_epoch_iters
            loss_log.append(cum_loss)
            
            if verbose:
                print(f"Epoch #{self.n_epochs}: loss={cum_loss}")
            
            self.n_epochs += 1

            if self.after_epoch_callback is not None:
                self.after_epoch_callback(self, cum_loss)

            if n_epochs is not None:
                adjust_learning_rate(optimizer, self.lr, self.n_epochs, n_epochs)
            
        return loss_log
    
    def _eval_with_pooling(self, x, mask=None, slicing=None, encoding_window=None):
        out_t, out_s = self.net(x.to(self.device, non_blocking=True))
        out = torch.cat([out_t[:, -1], out_s[:, -1]], dim=-1)
        return rearrange(out.cpu(), 'b d -> b () d')
    
    def encode(self, data, mode, mask=None, encoding_window=None, casual=False, 
               sliding_length=None, sliding_padding=0, batch_size=None):
        if mode == 'forecasting':
            encoding_window = None
            slicing = None
        else:
            raise NotImplementedError(f"mode {mode} has not been implemented")

        assert data.ndim == 3
        if batch_size is None:
            batch_size = self.batch_size
        n_samples, ts_l, _ = data.shape

        org_training = self.net.training
        self.net.eval()
        
        dataset = TensorDataset(torch.from_numpy(data).to(torch.float))
        loader = DataLoader(dataset, batch_size=batch_size)
        
        with torch.no_grad():
            output = []
            for batch in loader:
                x = batch[0]
                if sliding_length is not None:
                    reprs = []
                    if n_samples < batch_size:
                        calc_buffer = []
                        calc_buffer_l = 0
                    for i in range(0, ts_l, sliding_length):
                        l = i - sliding_padding
                        r = i + sliding_length + (sliding_padding if not casual else 0)
                        x_sliding = torch_pad_nan(
                            x[:, max(l, 0):min(r, ts_l)],
                            left=-l if l < 0 else 0,
                            right=r - ts_l if r > ts_l else 0,
                            dim=1
                        )
                        if n_samples < batch_size:
                            if calc_buffer_l + n_samples > batch_size:
                                out = self._eval_with_pooling(
                                    torch.cat(calc_buffer, dim=0),
                                    mask,
                                    slicing=slicing,
                                    encoding_window=encoding_window
                                )
                                reprs += torch.split(out, n_samples)
                                calc_buffer = []
                                calc_buffer_l = 0
                            calc_buffer.append(x_sliding)
                            calc_buffer_l += n_samples
                        else:
                            out = self._eval_with_pooling(
                                x_sliding,
                                mask,
                                slicing=slicing,
                                encoding_window=encoding_window
                            )
                            reprs.append(out)

                    if n_samples < batch_size:
                        if calc_buffer_l > 0:
                            out = self._eval_with_pooling(
                                torch.cat(calc_buffer, dim=0),
                                mask,
                                slicing=slicing,
                                encoding_window=encoding_window
                            )
                            reprs += torch.split(out, n_samples)
                    
                    out = torch.cat(reprs, dim=1)
                    if encoding_window == 'full_series':
                        out = F.max_pool1d(
                            out.transpose(1, 2).contiguous(),
                            kernel_size=out.size(1),
                        ).squeeze(1)
                else:
                    out = self._eval_with_pooling(x, mask, encoding_window=encoding_window)
                    if encoding_window == 'full_series':
                        out = out.squeeze(1)
                        
                output.append(out)
                
            output = torch.cat(output, dim=0)

        self.net.train(org_training)
        return output.numpy()
    
    def save(self, fn):
        torch.save(self.net.state_dict(), fn)
    
    def load(self, fn):
        state_dict = torch.load(fn, map_location=self.device)
        self.net.load_state_dict(state_dict)


def adjust_learning_rate(optimizer, lr, epoch, epochs):
    """Decay the learning rate based on schedule"""
    lr *= 0.5 * (1. + math.cos(math.pi * epoch / epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr