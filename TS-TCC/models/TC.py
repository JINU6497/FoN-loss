import torch
import torch.nn as nn
from .attention import Seq_Transformer
import os
import pandas as pd


class TC(nn.Module):
    def __init__(self, configs, dataset, dataset_name, device, clustering):
        super(TC, self).__init__()
        self.num_channels = configs.final_out_channels
        self.timestep = configs.TC.timesteps
        
        if dataset == 'UCR':
            dataset_path = f"../datasets/{dataset}/{dataset_name}"
            train_file = os.path.join(dataset_path, dataset_name + "_TRAIN.tsv")
            train_df = pd.read_csv(train_file, sep='\t', header=None)
            features_len = train_df.shape[1]
            timestep = int((features_len // 8) // 2.5)
            self.timestep = timestep
            
        self.Wk = nn.ModuleList([nn.Linear(configs.TC.hidden_dim, self.num_channels) for _ in range(self.timestep)])
        self.lsoftmax = nn.LogSoftmax(dim=-1)
        self.device = device
        self.clustering = clustering
        
        self.projection_head = nn.Sequential(
            nn.Linear(configs.TC.hidden_dim, configs.final_out_channels // 2),
            nn.BatchNorm1d(configs.final_out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(configs.final_out_channels // 2, configs.final_out_channels // 4),
        )

        self.seq_transformer = Seq_Transformer(
            patch_size=self.num_channels, 
            dim=configs.TC.hidden_dim, 
            depth=4, 
            heads=4, 
            mlp_dim=64
        )

    def forward(self, features_aug1, features_aug2, cluster_labels, loss_weight_matrix, clustering):
        """
        Temporal Contrasting with FoN loss
        
        Args:
            features_aug1, features_aug2: (batch_size, #channels, seq_len)
            cluster_labels: (batch_size, seq_len) or (batch_size,)
            loss_weight_matrix: (batch_size, C, C) Anchor-to-Sample weight matrix (identical copies)
            clustering: 0 or 1, whether FoN weighting is applied
        """
        z_aug1 = features_aug1.transpose(1, 2)  # (B, seq_len, channels)
        z_aug2 = features_aug2.transpose(1, 2)  # (B, seq_len, channels)
        
        batch = z_aug1.shape[0]
        seq_len = z_aug1.shape[1]
        
        timestep = self.timestep
        if seq_len <= timestep:
            timestep = int(seq_len // 2)
        
        # random start point
        t_samples = torch.randint(seq_len - timestep, size=(1,)).long().to(self.device)
        
        indices = t_samples + torch.arange(1, timestep + 1, device=self.device)  # (timestep,)
        encode_samples = z_aug2[:, indices, :].permute(1, 0, 2)  # (timestep, B, channels)
        
        # context vector
        forward_seq = z_aug1[:, :t_samples + 1, :]
        c_t = self.seq_transformer(forward_seq)
        
        # one linear predictor per future timestep
        pred = torch.stack([self.Wk[i](c_t) for i in range(timestep)], dim=0)  # (timestep, B, channels)
        
        if clustering == 0:
            nce = self._compute_nce_vanilla(encode_samples, pred, timestep, batch)
        else:
            nce = self._compute_nce_fon(encode_samples, pred, timestep, batch, 
                                        cluster_labels, loss_weight_matrix)
        
        nce /= -1.0 * batch * timestep
        return nce, self.projection_head(c_t)
    
    def _compute_nce_vanilla(self, encode_samples, pred, timestep, batch):
        """NCE loss of the temporal contrasting module without FoN weighting."""
        # encode_samples, pred: (timestep, B, C)
        total = torch.bmm(encode_samples, pred.transpose(1, 2))  # (timestep, B, B)
        log_softmax = self.lsoftmax(total)  # (timestep, B, B)
        
        # sum of the diagonal (positive pairs) over all timesteps
        diag_indices = torch.arange(batch, device=encode_samples.device)
        nce = log_softmax[:, diag_indices, diag_indices].sum()
        
        return nce
    
    def _compute_nce_fon(self, encode_samples, pred, timestep, batch, 
                         cluster_labels, loss_weight_matrix):
        """
        NCE loss of the temporal contrasting module with FoN weighting:
        log(alpha * exp(sim)) = log(alpha) + sim.
        """
        # cluster_labels: (B, seq_len) or (B,)
        if cluster_labels.dim() == 2:
            cluster_labels_int = cluster_labels[:, 0].long()  # (B,) instance-level labels
        else:
            cluster_labels_int = cluster_labels.long()  # (B,)
        
        weight_matrix = loss_weight_matrix[0]  # (C, C)
        
        # total_dist_matrix[i, j] = weight_matrix[cluster_i, cluster_j]
        total_dist_matrix = weight_matrix[cluster_labels_int][:, cluster_labels_int]  # (B, B)
        log_weights = torch.log(total_dist_matrix)  # (B, B)
        
        total = torch.bmm(encode_samples, pred.transpose(1, 2))  # (timestep, B, B)
        
        # add log(weight), broadcast over all timesteps
        weighted_total = total + log_weights.unsqueeze(0)  # (timestep, B, B)
        log_softmax = self.lsoftmax(weighted_total)  # (timestep, B, B)
        
        # sum of the diagonal (positive pairs) over all timesteps
        diag_indices = torch.arange(batch, device=encode_samples.device)
        nce = log_softmax[:, diag_indices, diag_indices].sum()
        
        return nce