import os
import time

import numpy as np
import pandas as pd
from scipy.io.arff import loadarff
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from utils import generate_mask
from models.clustering import get_k_means_cluster_pos_dist
from utils import normalize_with_mask
from sklearn.model_selection import train_test_split


def load_UCR(dataset, num_cluster, clustering, validation, cluster_method, weighting_method, distance_metric, load_tp: bool = True):
    train_file = os.path.join('../../datasets/UCR', dataset, dataset + "_TRAIN.tsv")
    test_file = os.path.join('../../datasets/UCR', dataset, dataset + "_TEST.tsv")
    train_df = pd.read_csv(train_file, sep='\t', header=None)
    test_df = pd.read_csv(test_file, sep='\t', header=None)
    train_array = np.array(train_df)
    test_array = np.array(test_df)

    # validation initialization
    valid =0
    valid_labels =0
    
    # Move the labels to {0, ..., L-1}
    labels = np.unique(train_array[:, 0])
    transform = {}
    for i, l in enumerate(labels):
        transform[l] = i

    train = train_array[:, 1:].astype(np.float64)
    train_labels = np.vectorize(transform.get)(train_array[:, 0])
    test = test_array[:, 1:].astype(np.float64)
    test_labels = np.vectorize(transform.get)(test_array[:, 0])
    
    if validation:
        train, valid, train_labels, valid_labels = train_test_split(train, train_labels, test_size=0.2, random_state=12, shuffle=True)

    loss_weight_matrix = 0
    cluster_labels, scaled_data, og_cluster_labels = None, None, None
    
    # extend dim to NTC
    train, test = train[..., np.newaxis], test[..., np.newaxis]
    p = 1
    mask_tr, mask_te = generate_mask(train, p), generate_mask(test, p)
    
    # Normalization for non-normalized datasets
    # To keep the amplitude information, we do not normalize values over
    # individual time series, but on the whole dataset
    if dataset in [
        'AllGestureWiimoteX',
        'AllGestureWiimoteY',
        'AllGestureWiimoteZ',
        'BME',
        'Chinatown',
        'Crop',
        'EOGHorizontalSignal',
        'EOGVerticalSignal',
        'Fungi',
        'GestureMidAirD1',
        'GestureMidAirD2',
        'GestureMidAirD3',
        'GesturePebbleZ1',
        'GesturePebbleZ2',
        'GunPointAgeSpan',
        'GunPointMaleVersusFemale',
        'GunPointOldVersusYoung',
        'HouseTwenty',
        'InsectEPGRegularTrain',
        'InsectEPGSmallTrain',
        'MelbournePedestrian',
        'PickupGestureWiimoteZ',
        'PigAirwayPressure',
        'PigArtPressure',
        'PigCVP',
        'PLAID',
        'PowerCons',
        'Rock',
        'SemgHandGenderCh2',
        'SemgHandMovementCh2',
        'SemgHandSubjectCh2',
        'ShakeGestureWiimoteZ',
        'SmoothSubspace',
        'UMD'
    ] or p != 1:
        scaler = StandardScaler()
        cluster_train_array = np.nan_to_num(train, nan=0)
        if clustering:
            cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(cluster_train_array, distance_metric, num_cluster, cluster_method, weighting_method)
            og_cluster_labels = cluster_labels.copy()
            cluster_labels = cluster_labels.reshape(len(cluster_labels), 1)     # (150, 1)
            cluster_labels = cluster_labels.repeat(train.shape[1], axis=1)      # (150, 301)
            cluster_labels = cluster_labels[..., np.newaxis]                    # (150, 301, 1)

        train, test = normalize_with_mask(train, mask_tr, test, mask_te, scaler)
    else:
        cluster_train_array = np.nan_to_num(train, nan=0)
        if clustering:
            cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(cluster_train_array, distance_metric, num_cluster, cluster_method, weighting_method)
            og_cluster_labels = cluster_labels.copy()
            cluster_labels = cluster_labels.reshape(len(cluster_labels), 1)     # (150, 1)
            cluster_labels = cluster_labels.repeat(train.shape[1], axis=1)      # (150, 301)
            cluster_labels = cluster_labels[..., np.newaxis]                    # (150, 301, 1)

    if load_tp:
        tp = np.linspace(0, 1, train.shape[1], endpoint=True).reshape(1, -1, 1)
        train = np.concatenate((train, np.repeat(tp, train.shape[0], axis=0)), axis=-1)
        test = np.concatenate((test, np.repeat(tp, test.shape[0], axis=0)), axis=-1)

    if clustering:
        train = np.concatenate((train, cluster_labels), axis=-1)            # (150, 301, 2)

    return {'x': train, 'mask': mask_tr}, train_labels, {'x': test, 'mask': mask_te}, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels


def load_UEA(dataset, num_cluster, clustering, validation, cluster_method, weighting_method, distance_metric, load_tp: bool = True):
    train_data = loadarff(f'../../datasets/UEA/{dataset}/{dataset}_TRAIN.arff')[0]
    test_data = loadarff(f'../../datasets/UEA/{dataset}/{dataset}_TEST.arff')[0]
    
    def extract_data(data):
        res_data = []
        res_labels = []
        for t_data, t_label in data:
            t_data = np.array([ d.tolist() for d in t_data ])
            t_label = t_label.decode("utf-8")
            res_data.append(t_data)
            res_labels.append(t_label)
        return np.array(res_data).swapaxes(1, 2), np.array(res_labels)
    
    train_X, train_y = extract_data(train_data) # train_X = (instance, timestamp, features)
    test_X, test_y = extract_data(test_data)

    # validation initialization
    valid_X = 0
    valid_y = 0

    p = 1
    mask_tr, mask_te = generate_mask(train_X, p), generate_mask(test_X, p)
    scaler = StandardScaler()

    train_X, test_X = normalize_with_mask(train_X, mask_tr, test_X, mask_te, scaler)

    if validation:
        train_X, valid_X, train_y, valid_y = train_test_split(train_X, train_y, test_size=0.2, random_state=12)

    cluster_train_array = np.nan_to_num(train_X, nan = 0) # (instance, ts, features)
    
    # loss_weight_matrix initialization
    loss_weight_matrix = 0
    cluster_labels, scaled_data, og_cluster_labels = None, None, None
    
    if clustering:
        cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(cluster_train_array, distance_metric, num_cluster, cluster_method, weighting_method)
        og_cluster_labels = cluster_labels.copy()
        cluster_labels = cluster_labels.reshape(len(cluster_labels), 1, 1) # (ts, 1)
        # train.shape = (instance, ts, feature)
        cluster_labels = cluster_labels.repeat(train_X.shape[1], axis = 1)

    if load_tp:
        tp = np.linspace(0, 1, train_X.shape[1], endpoint=True).reshape(1, -1, 1)
        train_X = np.concatenate((train_X, np.repeat(tp, train_X.shape[0], axis=0)), axis=-1)
        test_X = np.concatenate((test_X, np.repeat(tp, test_X.shape[0], axis=0)), axis=-1)

    if clustering:
        train_X = np.concatenate((train_X, cluster_labels), axis = -1)

    labels = np.unique(train_y)
    transform = {k: i for i, k in enumerate(labels)}
    train_y = np.vectorize(transform.get)(train_y)
    test_y = np.vectorize(transform.get)(test_y)
    valid_y = np.vectorize(transform.get)(valid_y)
    return {'x': train_X, 'mask': mask_tr}, train_y, {'x': test_X, 'mask': mask_te}, test_y, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels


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

def load_forecast_csv(dataset, num_cluster, clustering, cluster_method, weighting_method, distance_metric, offset=0, load_tp: bool = True):
    data = pd.read_csv(f'../../datasets/{dataset}.csv', index_col='date', parse_dates=True)
    dt_tp = data.index
    dt_embed = _get_time_features(data.index)
    n_covariate_cols = dt_embed.shape[-1] if offset == 0 else 0
    
    loss_weight_matrix = 0
    scaled_data = None
    cluster_labels = None
    og_cluster_labels = None
    
    data = data.to_numpy()

    if dataset == 'ETTh1' or dataset == 'ETTh2':
        train_slice = slice(None, 12 * 30 * 24)
        valid_slice = slice(12 * 30 * 24 - offset, 16 * 30 * 24)
        test_slice = slice(16 * 30 * 24 - offset, 20 * 30 * 24)
    elif dataset == 'ETTm1' or dataset == 'ETTm2':
        train_slice = slice(None, 12 * 30 * 24 * 4)
        valid_slice = slice(12 * 30 * 24 * 4 - offset, 16 * 30 * 24 * 4)
        test_slice = slice(16 * 30 * 24 * 4 - offset, 20 * 30 * 24 * 4)
    else:
        train_slice = slice(None, int(0.6 * len(data)))
        valid_slice = slice(int(0.6 * len(data)), int(0.8 * len(data)))
        test_slice = slice(int(0.8 * len(data)), None)

    def fixed_mask_timestamp(num, mask):
        mask_time = np.ones((mask.shape[0], mask.shape[1]))
        mask_time[np.where(mask.mean(axis=-1) == 0.)] = 0
        return np.concatenate((np.repeat(mask_time[..., np.newaxis], num, axis=-1), mask), axis=-1)
    
    # ========== TIME-AXIS CLUSTERING (Before normalization) ==========
    if clustering:
        # Cluster each time point (row) based on its feature values
        cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(
            data, 
            distance_metric, 
            num_cluster, 
            cluster_method, 
            weighting_method
        )
        og_cluster_labels = cluster_labels.copy()  # (T,)

    scaler = StandardScaler().fit(data[train_slice])
    data = scaler.transform(data)
    
    # to N x T x C
    if dataset in ('electricity'):
        data = np.expand_dims(data.T, -1)  # Each variable is an instance rather than a feature
    else:
        data = np.expand_dims(data, 0)

    p = 1
    mask_tr, mask_va, mask_te = generate_mask(data[:, train_slice], p), \
                                generate_mask(data[:, valid_slice], p), \
                                generate_mask(data[:, test_slice], p)
    scaler = StandardScaler()

    train_x, valid_x = normalize_with_mask(data[:, train_slice], mask_tr, data[:, valid_slice], mask_va, scaler)
    _, test_x = normalize_with_mask(data[:, train_slice], mask_tr, data[:, test_slice], mask_te, scaler)
    data = np.concatenate((train_x, valid_x, test_x), axis=1)
    mask = np.concatenate([mask_tr, mask_va, mask_te], axis=1)
    
    if n_covariate_cols > 0:
        dt_mask, dv_mask, d_mask = fixed_mask_timestamp(n_covariate_cols, mask_tr[:1]), \
                                   fixed_mask_timestamp(n_covariate_cols, mask_va[:1]), \
                                   fixed_mask_timestamp(n_covariate_cols, mask_te[:1])

        dt, dv, d = dt_embed[train_slice], dt_embed[valid_slice], dt_embed[test_slice]
        dt[dt_mask[0][:, :n_covariate_cols] == 0], dv[dv_mask[0][:, :n_covariate_cols] == 0], d[d_mask[0][:, :n_covariate_cols] == 0] = np.nan, np.nan, np.nan
        dt_embed = np.concatenate((dt, dv, d), axis=0)

        dt_scaler = scaler.fit(dt)
        dt_embed = np.expand_dims(dt_scaler.transform(dt_embed), 0)
        dt_embed[np.isnan(dt_embed)] = 0
        data = np.concatenate([np.repeat(dt_embed, data.shape[0], axis=0), data], axis=-1)
        mask_tr, mask_va, mask_te = dt_mask, dv_mask, d_mask
        mask = np.concatenate([mask_tr, mask_va, mask_te], axis=1)
        
    if load_tp:
        dt_tp = [dt_tp[train_slice], dt_tp[valid_slice], dt_tp[test_slice]]
        tp = np.concatenate([[time.mktime(t.timetuple()) for t in tp] for tp in dt_tp])
        scaler_hat = MinMaxScaler().fit(tp.reshape(-1, 1))
        data = np.concatenate([data, np.expand_dims(scaler_hat.transform(tp.reshape(-1, 1)), 0)], axis=-1)
    # ========== ADD CLUSTER LABELS TO LAST DIMENSION ==========
    if clustering:
        # Slice cluster labels to match train/valid/test splits
        cluster_train = cluster_labels[train_slice]
        cluster_valid = cluster_labels[valid_slice]
        cluster_test = cluster_labels[test_slice]
        
        # Concatenate sliced cluster labels (same order as data concatenation)
        cluster_labels_sliced = np.concatenate([cluster_train, cluster_valid, cluster_test])
        
        # Current data shape: (N, T, C) where N=instances, T=time, C=features
        N, T, C = data.shape
        
        assert T == len(cluster_labels_sliced), f"Time dimension mismatch: data has {T} time points, cluster labels has {len(cluster_labels_sliced)}"
        
        # Reshape cluster_labels to match data dimensions
        if dataset == 'electricity':
            # For electricity: each variable is an instance
            # Repeat cluster labels for each instance
            cluster_labels_reshaped = np.tile(cluster_labels_sliced.reshape(1, -1, 1), (N, 1, 1))
        else:
            # For other datasets: single instance
            cluster_labels_reshaped = cluster_labels_sliced.reshape(1, -1, 1)  # Shape: (1, T, 1)
            
        # Concatenate cluster labels to the last dimension
        data = np.concatenate((data, cluster_labels_reshaped), axis=2)
        
    if dataset in ('ETTh1', 'ETTh2', 'electricity', 'WTH'):
        pred_lens = [24, 48, 168, 336, 720]
    else:
        pred_lens = [24, 48, 96, 288, 672]
        
    return {'x': data, 'mask': mask}, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, loss_weight_matrix, scaled_data, og_cluster_labels
