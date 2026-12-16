import numpy as np
from . import _eval_protocols as eval_protocols
from sklearn.preprocessing import label_binarize
from sklearn.metrics import average_precision_score
import os
import pandas as pd

def eval_classification(model, train_data, train_labels, test_data, test_labels, clustering, eval_protocol='linear'):
    assert train_labels.ndim == 1 or train_labels.ndim == 2
    
    if clustering:
        train_data = train_data[:, :, :-1]
    
    if test_data.ndim == 2:
        test_data = test_data[:, :, None]
        
    train_repr = model.encode(train_data, encoding_window='full_series' if train_labels.ndim == 1 else None)
    test_repr = model.encode(test_data, encoding_window='full_series' if train_labels.ndim == 1 else None)

    if eval_protocol == 'linear':
        fit_clf = eval_protocols.fit_lr
    elif eval_protocol == 'svm':
        fit_clf = eval_protocols.fit_svm
    elif eval_protocol == 'knn':
        fit_clf = eval_protocols.fit_knn
    else:
        assert False, 'unknown evaluation protocol'

    def merge_dim01(array):
        return array.reshape(array.shape[0]*array.shape[1], *array.shape[2:])

    if train_labels.ndim == 2:
        train_repr = merge_dim01(train_repr)
        train_labels = merge_dim01(train_labels)
        test_repr = merge_dim01(test_repr)
        test_labels = merge_dim01(test_labels)
    clf = fit_clf(train_repr, train_labels)

    acc = clf.score(test_repr, test_labels)
    if eval_protocol == 'linear':
        y_score = clf.predict_proba(test_repr)
    else:
        y_score = clf.decision_function(test_repr)
    test_labels_onehot = label_binarize(test_labels, classes=np.arange(train_labels.max()+1))
    auprc = average_precision_score(test_labels_onehot, y_score)
    
    
    return y_score, { 'acc': acc, 'auprc': auprc }

def classification_result_to_csv(task, method_name, path, eval_res, random_distance, random_distance_seed, validation, train_time, iter_times):
    """
    eval_res: dict -> acc, auprc
    """
    if 'UEA' in method_name:
        dataset = 'UEA'
    else:
        dataset = 'UCR'
        
    result_dir = os.path.join(path, task)
    
    if iter_times != 1:
        result_dir = os.path.join(path, task)
    
    if random_distance:
        result_dir = os.path.join(path, task)
    
    if validation:
        result_dir = os.path.join(path, task, "validation")
    
    os.makedirs(result_dir, exist_ok=True)
    
    if random_distance:
        result_file = f"{dataset}_aaai_results_ablation_{random_distance_seed}.csv"
    elif iter_times != 1:
        result_file = f"{dataset}_results_iter_times_epoch.csv"
    elif validation:
        result_file = f"{dataset}_validation_results.csv"
    else:
        result_file = f"{dataset}_results.csv"
    
    result_path = os.path.join(result_dir, result_file)
    
    eval_res['Method'] = method_name
    eval_res['ts2vec_train_time'] = train_time
    
    # new or empty result file
    if not os.path.exists(result_path) or os.path.getsize(result_path) == 0:
        results = pd.DataFrame(pd.Series(eval_res)).T
        columns = ['Method', 'acc', 'auprc', 'ts2vec_train_time']
        results = results[columns]
    else:
        try:
            past = pd.read_csv(result_path, index_col=0)
            current_result = pd.DataFrame(pd.Series(eval_res)).T
            results = pd.concat([past, current_result], ignore_index=True)
        except pd.errors.EmptyDataError:
            results = pd.DataFrame(pd.Series(eval_res)).T
            columns = ['Method', 'acc', 'auprc', 'ts2vec_train_time']
            results = results[columns]
    
    results.to_csv(result_path)
        
    return results