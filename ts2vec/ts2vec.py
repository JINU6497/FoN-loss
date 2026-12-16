import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from models import TSEncoder
from models.losses import hierarchical_contrastive_loss, hierarchical_soft_contrastive_loss, hierarchical_hcl_contrastive_loss
from utils import take_per_row, split_with_nan, centerize_vary_length_series, torch_pad_nan


class TS2Vec:
    '''The TS2Vec model with FoN loss'''
    
    def __init__(
        self,
        input_dims,
        clustering,
        task_type,
        iter_times,
        output_dims=320,
        hidden_dims=64,
        depth=10,
        device='cuda',
        lr=0.001,
        batch_size=16,
        max_train_length=None,
        temporal_unit=0,
        after_iter_callback=None,
        after_epoch_callback=None,
    ):
        super().__init__()
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.max_train_length = max_train_length
        self.temporal_unit = temporal_unit
        self.clustering = clustering
        self.task_type = task_type
        self.iter_times = iter_times
        
        self._net = TSEncoder(
            input_dims=input_dims, 
            output_dims=output_dims, 
            hidden_dims=hidden_dims, 
            depth=depth
        ).to(self.device)
        
        self.net = torch.optim.swa_utils.AveragedModel(self._net)
        self.net.update_parameters(self._net)
        
        self.after_iter_callback = after_iter_callback
        self.after_epoch_callback = after_epoch_callback
        
        self.n_epochs = 0
        self.n_iters = 0
    
    def fit(self, train_data, loss_weight_matrix, n_epochs=None, n_iters=None, verbose=False,
            soft_mat=None, tau_temp=0.0, prepared_hook=None, hcl_beta=0.0):
        '''Training the TS2Vec model with FoN loss.

        soft_mat: (N, N) SoftCLT soft instance assignments aligned with the rows of the *preprocessed*
        training data (after max_train_length splitting and all-NaN filtering). tau_temp > 0 enables the
        SoftCLT soft temporal loss. With soft_mat=None and tau_temp=0 the original FoN/TS2Vec path is used.
        prepared_hook(train_data) is called with the preprocessed array (used to precompute soft_mat).
        hcl_beta > 0 enables HCL hard negative weighting.'''
        use_soft = soft_mat is not None or tau_temp > 0
        assert train_data.ndim == 3
        
        if n_iters is None and n_epochs is None:
            data_size = train_data.size
            n_iters = 200 * self.iter_times if data_size <= 100000 else 600 * self.iter_times
            
        if self.max_train_length is not None:
            sections = train_data.shape[1] // self.max_train_length
            if sections >= 2:
                train_data = np.concatenate(split_with_nan(train_data, sections, axis=1), axis=0)
                
        temporal_missing = np.isnan(train_data).all(axis=-1).any(axis=0)
        if temporal_missing[0] or temporal_missing[-1]:
            train_data = centerize_vary_length_series(train_data)
            
        train_data = train_data[~np.isnan(train_data).all(axis=2).all(axis=1)]
        
        if prepared_hook is not None:
            return prepared_hook(train_data)
        if soft_mat is not None:
            assert soft_mat.shape[0] == train_data.shape[0], (soft_mat.shape, train_data.shape)
            soft_mat_t = torch.from_numpy(np.asarray(soft_mat)).float()
        if use_soft:
            train_dataset = TensorDataset(torch.from_numpy(train_data).to(torch.float), torch.arange(train_data.shape[0]))
        else:
            train_dataset = TensorDataset(torch.from_numpy(train_data).to(torch.float))
        train_loader = DataLoader(
            train_dataset, 
            batch_size=min(self.batch_size, len(train_dataset)), 
            shuffle=True, 
            drop_last=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )
        
        # move the weight matrix to the GPU once
        if self.clustering and loss_weight_matrix is not None:
            if isinstance(loss_weight_matrix, np.ndarray):
                loss_weight_matrix = torch.from_numpy(loss_weight_matrix).float().to(self.device)
            elif isinstance(loss_weight_matrix, torch.Tensor):
                loss_weight_matrix = loss_weight_matrix.float().to(self.device)
        
        optimizer = torch.optim.AdamW(self._net.parameters(), lr=self.lr)
        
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
                if self.max_train_length is not None and x.size(1) > self.max_train_length:
                    window_offset = np.random.randint(x.size(1) - self.max_train_length + 1)
                    x = x[:, window_offset:window_offset + self.max_train_length]
            
                x = x.to(self.device, non_blocking=True)
                
                ts_l = x.size(1)
                crop_l = np.random.randint(low=2 ** (self.temporal_unit + 1), high=ts_l + 1)
                crop_left = np.random.randint(ts_l - crop_l + 1)
                crop_right = crop_left + crop_l
                crop_eleft = np.random.randint(crop_left + 1)
                crop_eright = np.random.randint(low=crop_right, high=ts_l + 1)
                crop_offset = np.random.randint(low=-crop_eleft, high=ts_l - crop_eright + 1, size=x.size(0))
                
                optimizer.zero_grad()
                
                cluster_label_1 = 0
                cluster_label_2 = 0
                
                if self.clustering:
                    input_1_all = take_per_row(x, crop_offset + crop_eleft, crop_right - crop_eleft)
                    input_2_all = take_per_row(x, crop_offset + crop_left, crop_eright - crop_left)
                    
                    if self.task_type == 'forecasting':
                        input_1 = input_1_all[:, :, :-1]
                        cluster_label_1 = input_1_all[:, :, -1:].squeeze(-1)[:, -crop_l:]
                        input_2 = input_2_all[:, :, :-1]
                        cluster_label_2 = input_2_all[:, :, -1:].squeeze(-1)[:, :crop_l]
                        
                    elif self.task_type == 'classification':
                        input_1 = input_1_all[:, :, :-1]
                        cluster_label_1 = input_1_all[:, :, -1][:, -crop_l:]
                        input_2 = input_2_all[:, :, :-1]
                        cluster_label_2 = input_2_all[:, :, -1][:, :crop_l]
                        
                    # contiguous inputs keep FoN loss with an all-ones weight matrix identical to the baseline
                    input_1 = input_1.contiguous()
                    input_2 = input_2.contiguous()
                    out1 = self._net(input_1)[:, -crop_l:]
                    out2 = self._net(input_2)[:, :crop_l]
                else:
                    out1 = self._net(take_per_row(x, crop_offset + crop_eleft, crop_right - crop_eleft))[:, -crop_l:]
                    out2 = self._net(take_per_row(x, crop_offset + crop_left, crop_eright - crop_left))[:, :crop_l]
                    
                if hcl_beta > 0:
                    assert not use_soft, 'HCL and SoftCLT are not combined'
                    loss = hierarchical_hcl_contrastive_loss(
                        out1, out2,
                        cluster_label_1, cluster_label_2,
                        loss_weight_matrix,
                        self.task_type,
                        beta=hcl_beta,
                        temporal_unit=self.temporal_unit
                    )
                elif use_soft:
                    sl = None
                    if soft_mat is not None:
                        idx = batch[1]
                        sl = soft_mat_t[idx][:, idx]
                    loss = hierarchical_soft_contrastive_loss(
                        out1, out2,
                        cluster_label_1, cluster_label_2,
                        loss_weight_matrix,
                        self.task_type,
                        soft_labels=sl, tau_temp=tau_temp,
                        temporal_unit=self.temporal_unit
                    )
                else:
                    loss = hierarchical_contrastive_loss(
                        out1, out2,
                        cluster_label_1, cluster_label_2,
                        loss_weight_matrix,
                        self.task_type,
                        alpha=0.5,
                        temporal_unit=self.temporal_unit
                    )
                
                loss.backward()
                optimizer.step()
                self.net.update_parameters(self._net)
                    
                cum_loss += loss.item()
                n_epoch_iters += 1
                self.n_iters += 1
                
                if self.after_iter_callback is not None:
                    self.after_iter_callback(self, loss.item())
            
            if interrupted:
                break
            
            cum_loss /= n_epoch_iters
            loss_log.append(cum_loss)
            
            if verbose:
                print(f"Epoch #{self.n_epochs}: loss={cum_loss}")
                
            self.n_epochs += 1
            
            if self.after_epoch_callback is not None:
                self.after_epoch_callback(self, cum_loss)
            
        return loss_log, loss
    
    def _eval_with_pooling(self, x, mask=None, slicing=None, encoding_window=None):
        out = self.net(x.to(self.device, non_blocking=True), mask)
        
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
    
    def encode(self, data, mask=None, encoding_window=None, casual=False, 
               sliding_length=None, sliding_padding=0, batch_size=None):
        '''Compute representations using the model.'''
        assert self.net is not None, 'please train or load a net first'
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
                                    slicing=slice(sliding_padding, sliding_padding + sliding_length),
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
                                slicing=slice(sliding_padding, sliding_padding + sliding_length),
                                encoding_window=encoding_window
                            )
                            reprs.append(out)

                    if n_samples < batch_size:
                        if calc_buffer_l > 0:
                            out = self._eval_with_pooling(
                                torch.cat(calc_buffer, dim=0),
                                mask,
                                slicing=slice(sliding_padding, sliding_padding + sliding_length),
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