import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from models.clustering import get_k_means_cluster_pos_dist

def _get_time_features(dt):
    return np.stack([
        dt.minute.to_numpy(),
        dt.hour.to_numpy(),
        dt.dayofweek.to_numpy(),
        dt.day.to_numpy(),
        dt.dayofyear.to_numpy(),
        dt.month.to_numpy(),
        dt.isocalendar().week.to_numpy(),
    ], axis=1).astype(np.float64)

def load_forecast_csv(name, n_cluster, clustering, cluster_method, weighting_method, distance_metric, hierarchical_linkage):
    data = pd.read_csv(f'../datasets/{name}.csv', index_col='date', parse_dates=True)
    dt_embed = _get_time_features(data.index)
    n_covariate_cols = dt_embed.shape[-1]
    scaled_data = None
    cluster_labels = None
    loss_weight_matrix = 0
    if clustering:
        cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(data, distance_metric, n_cluster, cluster_method, weighting_method, hierarchical_linkage)

    data = data.to_numpy()
        
    if name == 'ETTh1' or name == 'ETTh2':
        train_slice = slice(None, 12*30*24)
        valid_slice = slice(12*30*24, 16*30*24)
        test_slice = slice(16*30*24, 20*30*24)
    elif name == 'ETTm1' or name == 'ETTm2':
        train_slice = slice(None, 12*30*24*4)
        valid_slice = slice(12*30*24*4, 16*30*24*4)
        test_slice = slice(16*30*24*4, 20*30*24*4)
    else:
        train_slice = slice(None, int(0.6 * len(data)))
        valid_slice = slice(int(0.6 * len(data)), int(0.8 * len(data)))
        test_slice = slice(int(0.8 * len(data)), None)
    
    scaler = StandardScaler().fit(data[train_slice])
    data = scaler.transform(data)
    if name in ('electricity'):
        data = np.expand_dims(data.T, -1)  # Each variable is an instance rather than a feature
    else:
        data = np.expand_dims(data, 0)
    
    if n_covariate_cols > 0:
        dt_scaler = StandardScaler().fit(dt_embed[train_slice])
        dt_embed = np.expand_dims(dt_scaler.transform(dt_embed), 0)
        data = np.concatenate([np.repeat(dt_embed, data.shape[0], axis=0), data], axis=-1)
        
    # cluster_labels get same dim to data
    if clustering:
        cluster_labels = np.expand_dims(cluster_labels, axis=[0,2])
        if name == 'electricity':
            cluster_labels = np.repeat(cluster_labels, data.shape[0], axis=0)
            
        data = np.concatenate((data, cluster_labels), axis=2)
        
    if name in ('ETTh1', 'ETTh2', 'electricity', 'WTH', 'exchange_rate'):
        pred_lens = [24, 48, 168, 336, 720]
    else:
        pred_lens = [24, 48, 96, 288, 672]
    return data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, loss_weight_matrix, scaled_data, cluster_labels
