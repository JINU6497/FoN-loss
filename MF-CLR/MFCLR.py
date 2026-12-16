import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from encoder import BackboneEncoder, Projector
from lossfunc import combine_loss
from util_func import take_per_row_multigrain, split_with_nan, centerize_vary_length_series, torch_pad_nan


class MF_CLR:
    def __init__(self, input_dims, grain_split, total_dim, task='forecasting', clustering=0, 
                 output_dims=None, hidden_dims=256, depth=7, device='cpu', lr=0.001, 
                 batch_size=64, max_train_length=None, temporal_unit=0, ph_dim=128, 
                 after_iter_callback=None, after_epoch_callback=None, projection=True, da="proposed"):
        
        super().__init__()
        self.task = task
        self.clustering = clustering
        self.device = device
        
        if output_dims is not None:
            self.output_dim_list = [output_dims for _ in range(len(grain_split) - 1)]
        else:
            self.output_dim_list = [320 for _ in range(len(grain_split) - 1)]
        
        self.lr = lr
        self.batch_size = batch_size
        self.max_train_length = max_train_length
        self.temporal_unit = temporal_unit
        self.grain_split_list = grain_split
        
        assert len(self.output_dim_list) == len(self.grain_split_list) - 1
        
        # Initialize networks
        self._net_list, self.net_list = [], []
        for l in range(len(grain_split) - 1):
            if len(self.net_list) == 0:
                input_dim_l = input_dims
                output_dim_l = self.output_dim_list[0]
            else:
                if projection is False:
                    input_dim_l = self.output_dim_list[l - 1]
                    output_dim_l = self.output_dim_list[l]
                else:
                    input_dim_l = self.output_dim_list[l - 1] + ph_dim * l
                    output_dim_l = self.output_dim_list[l] + ph_dim * l
            
            _net = BackboneEncoder(
                input_dims=input_dim_l,
                output_dims=output_dim_l,
                hidden_dims=hidden_dims,
                depth=depth,
            ).to(self.device)
            
            net = torch.optim.swa_utils.AveragedModel(_net)
            net.update_parameters(_net)
            self._net_list.append(_net)
            self.net_list.append(net)
        
        # Initialize projectors
        self.ph_list = []
        for l in range(len(grain_split) - 1):
            projector = Projector(
                input_dims=grain_split[l + 1] - grain_split[l],
                h1=int(ph_dim / 2),
                h2=ph_dim,
            ).to(self.device)
            self.ph_list.append(projector)

        self.after_iter_callback = after_iter_callback
        self.after_epoch_callback = after_epoch_callback
        self.projection = projection
        
        assert da in ["proposed", "scaling", "shifting", "jittering", "permutation", "random mask"]
        self.da_method = da

        self.n_epochs = 0
        self.n_iters = 0
    
    def fit(self, train_data, weight_matrix, n_epochs=None, n_iters=None, verbose=False, soft_mat=None, prepared_hook=None):
        """Training with optional FoN weighting (weight_matrix) and SoftCLT soft assignments (soft_mat)."""
        assert train_data.ndim == 3
        
        # move the weight matrix to the GPU once
        if self.clustering and weight_matrix is not None:
            if not torch.is_tensor(weight_matrix):
                weight_matrix_tensor = torch.from_numpy(weight_matrix).float().to(self.device)
            else:
                weight_matrix_tensor = weight_matrix.float().to(self.device)
        else:
            weight_matrix_tensor = None
        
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
        if prepared_hook is not None:   # SoftCLT: DTW on the prepared features
            return prepared_hook(train_data[..., :-1] if self.clustering else train_data)
        soft_mat_t = None
        if soft_mat is not None:
            soft_mat_t = torch.from_numpy(np.asarray(soft_mat)).float()
            assert soft_mat_t.shape[0] == train_data.shape[0], (soft_mat_t.shape, train_data.shape)
        
        if soft_mat_t is not None:
            train_dataset = TensorDataset(torch.from_numpy(train_data).to(torch.float), torch.arange(train_data.shape[0]))
        else:
            train_dataset = TensorDataset(torch.from_numpy(train_data).to(torch.float))
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(self.batch_size, len(train_dataset)),
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=True
        )
        
        # Optimizers and schedulers
        optimizer_list, scheduler_list = [], []
        for g in range(len(self.grain_split_list) - 1):
            optimizer = torch.optim.AdamW(
                list(self._net_list[g].parameters()) + list(self.ph_list[g].parameters()),
                lr=self.lr
            )
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)
            optimizer_list.append(optimizer)
            scheduler_list.append(scheduler)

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
                
                x = batch[0]
                sl_batch = soft_mat_t[batch[1]][:, batch[1]] if soft_mat_t is not None else None
                
                if self.max_train_length is not None and x.size(1) > self.max_train_length:
                    window_offset = np.random.randint(x.size(1) - self.max_train_length + 1)
                    x = x[:, window_offset:window_offset + self.max_train_length]
                
                x = x.to(self.device, non_blocking=True)
                
                # the last channel holds the cluster labels
                if self.clustering:
                    cluster_labels = x[:, :, -1:]
                    x_features = x[:, :, :-1]
                    x_features = x_features.contiguous()
                else:
                    cluster_labels = None
                    x_features = x
                
                ts_l = x_features.size(1)
                
                grain_data_list = take_per_row_multigrain(
                    x_features,
                    np.random.randint(low=0, high=1, size=x_features.size(0)),
                    ts_l,
                    self.grain_split_list
                )
                
                out_embed = None
                
                for g in range(len(self.grain_split_list) - 1):
                    if g == 0:
                        fine_grained = grain_data_list[0].to(self.device, non_blocking=True)
                        coarse_grained = grain_data_list[1].to(self.device, non_blocking=True)
                    else:
                        fine_grained = out_embed
                        coarse_grained = grain_data_list[g + 1].to(self.device, non_blocking=True)
                    
                    this_optimizer = optimizer_list[g]
                    this_optimizer.zero_grad(set_to_none=True)
                    
                    out = self._net_list[g](fine_grained)
                    
                    # augmentation on the GPU
                    noise = torch.randn_like(fine_grained) * 0.01
                    scaling = 1.0 + torch.randn(fine_grained.size(0), 1, 1, device=self.device) * 0.1
                    fine_grained_aug = fine_grained * scaling + noise
                    out_aug = self._net_list[g](fine_grained_aug)
                    
                    # resample the cluster labels to the lengths of the fine and coarse grains
                    if self.clustering and cluster_labels is not None:
                        B, T_out, C = out.shape
                        T_cl = cluster_labels.size(1)
                        T_coarse = coarse_grained.size(1)
                        
                        # fine-grained labels
                        if T_out != T_cl:
                            fine_cluster_adjusted = F.interpolate(
                                cluster_labels.transpose(1, 2),
                                size=T_out,
                                mode='nearest'
                            ).transpose(1, 2)
                        else:
                            fine_cluster_adjusted = cluster_labels
                        
                        # coarse-grained labels
                        if T_coarse != T_cl:
                            coarse_cluster_adjusted = F.interpolate(
                                cluster_labels.transpose(1, 2),
                                size=T_coarse,
                                mode='nearest'
                            ).transpose(1, 2)
                        else:
                            coarse_cluster_adjusted = cluster_labels
                        
                        grain_loss = combine_loss(
                            z1=out, z2=out_aug,
                            f1=coarse_grained, f2=coarse_grained,
                            cl1=fine_cluster_adjusted, cl2=fine_cluster_adjusted,
                            cl_matrix=weight_matrix_tensor,
                            clustering=True,
                            task_type=self.task,
                            verbose=False
                        )
                    else:
                        grain_loss = combine_loss(
                            z1=out, z2=out_aug,
                            f1=coarse_grained, f2=coarse_grained,
                            cl1=None, cl2=None, cl_matrix=None,
                            clustering=False,
                            verbose=False, soft_labels=sl_batch
                        )
                    
                    grain_loss.backward()
                    
                    # input of the next grain
                    with torch.no_grad():
                        fine_embed = out.detach()
                        if self.projection:
                            coarse_embed = self.ph_list[g](coarse_grained).detach()
                            out_embed = torch.cat([fine_embed, coarse_embed], dim=2)
                        else:
                            out_embed = fine_embed
                    
                    this_optimizer.step()
                    self.net_list[g].update_parameters(self._net_list[g])
                    
                    cum_loss += grain_loss.item()
                    n_epoch_iters += 1
                    self.n_iters += 1
                    
                    if self.after_iter_callback is not None:
                        self.after_iter_callback(self, grain_loss.item())
            
            if interrupted:
                break
            
            cum_loss /= n_epoch_iters
            loss_log.append(cum_loss)
            
            if verbose:
                print(f"Epoch #{self.n_epochs}: loss={cum_loss:.6f}")
            
            self.n_epochs += 1
            
            if self.after_epoch_callback is not None:
                self.after_epoch_callback(self, cum_loss)
            
            for scheduler in scheduler_list:
                scheduler.step()
        
        return loss_log
    
    def _eval_with_pooling(self, x, encoding_net, mask=None, slicing=None, encoding_window=None):
        """Evaluation with pooling"""
        out = encoding_net(x.to(self.device, non_blocking=True), mask)
        
        if encoding_window == 'full_series':
            if slicing is not None:
                out = out[:, slicing]
            out = F.max_pool1d(out.transpose(1, 2), kernel_size=out.size(1)).transpose(1, 2)
            
        elif isinstance(encoding_window, int):
            out = F.max_pool1d(
                out.transpose(1, 2),
                kernel_size=encoding_window,
                stride=1,
                padding=encoding_window // 2
            ).transpose(1, 2)
            if encoding_window % 2 == 0:
                out = out[:, :-1]
            if slicing is not None:
                out = out[:, slicing]
            
        elif encoding_window == 'multiscale':
            p = 0
            reprs = []
            while (1 << p) + 1 < out.size(1):
                t_out = F.max_pool1d(
                    out.transpose(1, 2),
                    kernel_size=(1 << (p + 1)) + 1,
                    stride=1,
                    padding=1 << p
                ).transpose(1, 2)
                if slicing is not None:
                    t_out = t_out[:, slicing]
                reprs.append(t_out)
                p += 1
            out = torch.cat(reprs, dim=-1)
        else:
            if slicing is not None:
                out = out[:, slicing]
        
        return out.cpu()

    def encode(self, data, mask=False, encoding_window=None, casual=False, 
               sliding_length=None, sliding_padding=0, batch_size=None):
        """Compute representations using the model."""
        for each_net in self.net_list:
            assert each_net is not None, 'please train or load a net first'
        assert data.ndim == 3
        
        if batch_size is None:
            batch_size = self.batch_size
        n_samples, ts_l, _ = data.shape

        org_training_list = []
        for each_net in self.net_list:
            org_training_list.append(each_net.training)
            each_net.eval()
        
        dataset = TensorDataset(torch.from_numpy(data).to(torch.float))
        loader = DataLoader(dataset, batch_size=batch_size, pin_memory=True)
        
        with torch.no_grad():
            output = []
            for batch in loader:
                x = batch[0]
                
                if sliding_length is not None:
                    reprs = []
                    for i in range(0, ts_l, sliding_length):
                        l = i - sliding_padding
                        r = i + sliding_length + (sliding_padding if not casual else 0)
                        x_sliding = torch_pad_nan(
                            x[:, max(l, 0):min(r, ts_l)],
                            left=-l if l < 0 else 0,
                            right=r - ts_l if r > ts_l else 0,
                            dim=1
                        )
                        
                        for g in range(len(self.grain_split_list) - 1):
                            if g == 0:
                                encoding_x = x_sliding[:, :, :self.grain_split_list[0]]
                                encoding_f = x_sliding[:, :, self.grain_split_list[0]:self.grain_split_list[1]]
                                out_g = self._eval_with_pooling(
                                    encoding_x, self.net_list[0],
                                    slicing=slice(sliding_padding, sliding_padding + sliding_length),
                                    encoding_window=encoding_window
                                )
                                out_f = self.ph_list[0](encoding_f.to(self.device, non_blocking=True)).cpu()
                            else:
                                encoding_x = torch.cat([out_g, out_f], dim=2)
                                out_g = self._eval_with_pooling(
                                    encoding_x, self.net_list[g],
                                    slicing=slice(sliding_padding, sliding_padding + sliding_length),
                                    encoding_window=encoding_window
                                )
                        reprs.append(out_g)
                    
                    out = torch.cat(reprs, dim=1)
                    if encoding_window == 'full_series':
                        out = F.max_pool1d(
                            out.transpose(1, 2).contiguous(),
                            kernel_size=out.size(1),
                        ).squeeze(1)
                else:
                    for g in range(len(self.grain_split_list) - 1):
                        if g == 0:
                            encoding_x = x[:, :, :self.grain_split_list[0]]
                            out_g = self._eval_with_pooling(
                                encoding_x, self.net_list[0], mask, encoding_window=encoding_window
                            )
                            encoding_f = x[:, :, self.grain_split_list[0]:self.grain_split_list[1]]
                            out_f = self.ph_list[0](encoding_f.to(self.device, non_blocking=True)).cpu()
                        else:
                            encoding_x = torch.cat([out_g, out_f], dim=2)
                            out_g = self._eval_with_pooling(
                                encoding_x, self.net_list[g], mask, encoding_window=encoding_window
                            )
                            encoding_f = x[:, :, self.grain_split_list[g]:self.grain_split_list[g+1]]
                            out_f = self.ph_list[g](encoding_f.to(self.device, non_blocking=True)).cpu()
                    
                    out = torch.cat([out_g, out_f], dim=2)
                    if encoding_window == 'full_series':
                        out = out.squeeze(1)
                
                output.append(out)
            
            output = torch.cat(output, dim=0)

        for i in range(len(self.net_list)):
            self.net_list[i].train(org_training_list[i])
        
        return output.numpy()

    def save(self, file_name):
        param_dict = {}
        for g in range(len(self.grain_split_list) - 1):
            param_dict["encoder_" + str(g)] = self.net_list[g].state_dict()
            param_dict["projector_" + str(g)] = self.ph_list[g].state_dict()
        torch.save(param_dict, file_name)

    def load(self, file_name):
        param_dict = torch.load(file_name, map_location=self.device)
        for g in range(len(self.grain_split_list) - 1):
            self.net_list[g].load_state_dict(param_dict["encoder_" + str(g)])
            self.ph_list[g].load_state_dict(param_dict["projector_" + str(g)])