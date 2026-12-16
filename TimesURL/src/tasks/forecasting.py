import numpy as np
import pandas as pd
import time
import os
from . import _eval_protocols as eval_protocols

def generate_pred_samples(features, data, pred_len, drop=0):
    n = data.shape[1]
    features = features[:, :-pred_len]
    labels = np.stack([ data[:, i:1+n+i-pred_len] for i in range(pred_len)], axis=2)[:, 1:]
    features = features[:, drop:]
    labels = labels[:, drop:]
    return features.reshape(-1, features.shape[-1]), \
            labels.reshape(-1, labels.shape[2]*labels.shape[3])

def cal_metrics(pred, target):
    return {
        'MSE': ((pred - target) ** 2).mean(),
        'MAE': np.abs(pred - target).mean()
    }

def eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, clustering=False):
    """
    Evaluate forecasting performance
    
    Args:
        model: Trained model
        data: Dictionary with 'x' containing the data
        train_slice, valid_slice, test_slice: Data slices
        scaler: Data scaler
        pred_lens: List of prediction lengths
        n_covariate_cols: Number of covariate columns
        clustering: Whether clustering is enabled
    
    Data structure:
        - Without clustering: [..., covariates, features, timestamp]
        - With clustering: [..., covariates, features, timestamp, cluster_label]
    """
    padding = 200
    
    # Prepare data for encoding (remove cluster label if present)
    if clustering:
        # Remove cluster label (last dimension) for encoding
        data_for_encoding = {
            'x': data['x'][:, :, :-1],  # Remove cluster label
            'mask': data.get('mask', None)
        }
        print(f"Clustering enabled: Encoding data shape: {data_for_encoding['x'].shape}")
    else:
        data_for_encoding = data

    # Encode representations
    t = time.time()
    all_repr = model.encode(
        data_for_encoding,
        casual=True,
        sliding_length=1,
        sliding_padding=padding,
        batch_size=256
    )
    ts2vec_infer_time = time.time() - t
    
    # Split representations by time slices
    train_repr = all_repr[:, train_slice]
    valid_repr = all_repr[:, valid_slice]
    test_repr = all_repr[:, test_slice]
    
    # Extract actual data for evaluation
    # Remove covariate columns from the beginning
    # Remove timestamp (and cluster label if present) from the end
    if clustering:
        # Structure: [covariates, features, timestamp, cluster_label]
        # We want: [features] only
        train_data_full = data['x'][:, train_slice, n_covariate_cols:]
        valid_data_full = data['x'][:, valid_slice, n_covariate_cols:]
        test_data_full = data['x'][:, test_slice, n_covariate_cols:]
        
        # Remove timestamp and cluster label (last 2 dimensions)
        train_data = train_data_full[..., :-2]
        valid_data = valid_data_full[..., :-2]
        test_data = test_data_full[..., :-2]
    else:
        # Structure: [covariates, features, timestamp]
        # We want: [features] only
        train_data = data['x'][:, train_slice, n_covariate_cols:][..., :-1]  # Remove timestamp
        valid_data = data['x'][:, valid_slice, n_covariate_cols:][..., :-1]
        test_data = data['x'][:, test_slice, n_covariate_cols:][..., :-1]
    
    print(f"Evaluation data shapes:")
    print(f"  Train: repr={train_repr.shape}, data={train_data.shape}")
    print(f"  Valid: repr={valid_repr.shape}, data={valid_data.shape}")
    print(f"  Test: repr={test_repr.shape}, data={test_data.shape}")
    
    # Initialize result containers
    ours_result = {}
    lr_train_time = {}
    lr_infer_time = {}
    out_log = {}
    
    # Evaluate for each prediction length
    for pred_len in pred_lens:
        # Generate prediction samples
        train_features, train_labels = generate_pred_samples(train_repr, train_data, pred_len, drop=padding)
        valid_features, valid_labels = generate_pred_samples(valid_repr, valid_data, pred_len)
        test_features, test_labels = generate_pred_samples(test_repr, test_data, pred_len)
        
        # Train Ridge regression
        t = time.time()
        lr = eval_protocols.fit_ridge(train_features, train_labels, valid_features, valid_labels)
        lr_train_time[pred_len] = time.time() - t
        
        # Make predictions
        t = time.time()
        test_pred = lr.predict(test_features)
        lr_infer_time[pred_len] = time.time() - t
        
        # Reshape predictions and labels
        ori_shape = test_data.shape[0], -1, pred_len, test_data.shape[2]
        test_pred = test_pred.reshape(ori_shape)
        test_labels = test_labels.reshape(ori_shape)
        
        # Store results (metrics on the normalised scale)
        out_log[pred_len] = {
            'norm': test_pred,
            'norm_gt': test_labels,
        }
        
        ours_result[pred_len] = {
            'norm': cal_metrics(test_pred, test_labels),
        }
    
    # Compile evaluation results
    eval_res = {
        'ours': ours_result,
        'ts2vec_infer_time': ts2vec_infer_time,
        'lr_train_time': lr_train_time,
        'lr_infer_time': lr_infer_time
    }
    
    return out_log, eval_res

def forecast_result_to_csv(task, method_name, dataset, path, pred_lens, eval_res, random_distance, random_distance_seed, validation, train_time):
    result_path = os.path.join(path, task ,f"{dataset}_results.csv")

    column_names = [f"MSE_{pred_len}_norm" for pred_len in pred_lens] + [f"MAE_{pred_len}_norm" for pred_len in pred_lens]
    results = pd.DataFrame()
    
    value_dict ={}
    value_dict['Method'] = method_name
    results['Method'] = method_name
    for pred_len in eval_res['ours']:
        value_dict[f'MSE_{pred_len}_norm'] = eval_res['ours'][pred_len]['norm']['MSE']
        value_dict[f'MAE_{pred_len}_norm'] = eval_res['ours'][pred_len]['norm']['MAE']
        
    for column in column_names:
        results[column] = value_dict[column]
    
    results['train_time'] = train_time
    value_dict['train_time'] = train_time
    
    results = pd.concat([results, pd.DataFrame([value_dict])], ignore_index=True)
    
    if not os.path.exists(os.path.join(path, task)):
        os.makedirs(os.path.join(path, task))
        
    if os.path.exists(result_path):
        past = pd.read_csv(result_path, index_col=0)
        total = pd.concat([past, results], axis=0)
        total.to_csv(result_path)
    
    else:
        results.to_csv(result_path)
        
    print(value_dict)
    return results