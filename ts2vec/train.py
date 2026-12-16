# Limit BLAS/OpenMP threads; must run before numpy/torch are imported
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import torch
import numpy as np
import argparse
import sys
import time
import datetime
from ts2vec import TS2Vec
import tasks
import datautils
from utils import init_dl_program, name_with_datetime


def save_test_repr(model, test_data, test_labels, clustering, project_name, repr_save_dir):
    if repr_save_dir is None:
        raise ValueError('--repr_save_dir must be provided when --save_repr=1')
    if test_data.ndim == 2:
        test_data = test_data[:, :, None]
    test_repr = model.encode(test_data, encoding_window='full_series' if test_labels.ndim == 1 else None)
    if test_labels.ndim == 2:
        test_repr = test_repr.reshape(test_repr.shape[0] * test_repr.shape[1], *test_repr.shape[2:])
        test_labels = test_labels.reshape(test_labels.shape[0] * test_labels.shape[1], *test_labels.shape[2:])
    out_dir = os.path.join(repr_save_dir, project_name)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'test_repr.npy'), test_repr)
    np.save(os.path.join(out_dir, 'test_labels.npy'), test_labels)
    print(f'Saved test representations to {out_dir}')

def save_checkpoint_callback(
    save_every=1,
    unit='epoch'
):
    assert unit in ('epoch', 'iter')
    def callback(model, loss):
        n = model.n_epochs if unit == 'epoch' else model.n_iters
        if n % save_every == 0:
            model.save(f'{run_dir}/model_{n}.pkl')
    return callback

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', default= 'run_1',type = str, help='run_name')
    parser.add_argument('--dataset', type = str, help='The dataset name')
    parser.add_argument('--project_name', type = str, help='Run name used for the output files (set automatically)')
    parser.add_argument('--save_path', type = str, default="./results",help='The save path')
    parser.add_argument('--loader', type=str, required=True, help='The data loader used to load the experimental data. This can be set to UCR, UEA, or forecast_csv')
    parser.add_argument('--gpu', type=int, default=1, help='The gpu no. used for training and inference (defaults to 0)')
    parser.add_argument('--batch-size', type=int, default=16, help='The batch size (defaults to 8)')
    parser.add_argument('--lr', type=float, default=0.001, help='The learning rate (defaults to 0.001)')
    parser.add_argument('--repr-dims', type=int, default=320, help='The representation dimension (defaults to 320)')
    parser.add_argument('--max-train-length', type=int, default=3000, help='For sequence with a length greater than <max_train_length>, it would be cropped into some sequences, each of which has a length less than <max_train_length> (defaults to 3000)')
    parser.add_argument('--iters', type=int, default=None, help='The number of iterations')
    parser.add_argument('--epochs', type=int, default=None, help='The number of epochs')
    parser.add_argument('--save-every', type=int, default=None, help='Save the checkpoint every <save_every> iterations/epochs')
    parser.add_argument('--seed', type=int, default=42, help='The random seed')
    parser.add_argument('--max-threads', type=int, default=None, help='The maximum allowed number of threads used by this process')
    parser.add_argument('--eval', type=int, default = 1, help='Whether to perform evaluation after training')
    
    parser.add_argument('--iter_times', type=float, default=1, help='The ratio of times of raw iter (defaults to 1)')
    parser.add_argument('--clustering', type=int, default=1, help='Do clustering or not')
    parser.add_argument('--num_cluster', type=int, default=4, help='The number of cluster')
    parser.add_argument('--random_distance', type=int, default=0, help='For ablation, random distance or not')
    parser.add_argument('--random_distance_seed', type=int, default=0, help='The random seed of random_distance')
    parser.add_argument('--validation', type=int, default=0, help='validation or not')
    parser.add_argument('--save_repr', type=int, default=0, help='save test representations for visualization')
    parser.add_argument('--repr_save_dir', type=str, default=None, help='directory to save test representations')
    
    parser.add_argument('--cluster_method', type=str, default='kmeans')
    parser.add_argument('--weighting_method', type=str, default='original')
    parser.add_argument('--distance_metric', type=str, default='euclidean')
    
    parser.add_argument('--dbscan_eps', type=float, default=0.5, help='kept only for the names of the output files')
    parser.add_argument('--dbscan_minsample', type=int, default=5, help='kept only for the names of the output files')
    
    parser.add_argument('--hierarchical_linkage', type=str, default='average', help='hierarchical linkage')
    parser.add_argument('--tau_inst', type=float, default=0.0, help='SoftCLT soft instance temperature (0: hard instance CL)')
    parser.add_argument('--tau_temp', type=float, default=0.0, help='SoftCLT soft temporal temperature (0: hard temporal CL)')
    parser.add_argument('--softclt_cache', type=str, default='softclt_cache', help='directory of cached DTW similarity matrices')
    parser.add_argument('--softclt_precompute', type=int, default=0, help='1: only compute and cache the DTW similarity matrix, then exit')
    parser.add_argument('--cluster_norm', type=str, default='instance', choices=['instance', 'global'], help='z-normalisation before clustering: per clustering vector (paper) or dimension-wise across training vectors')
    parser.add_argument('--hcl_beta', type=float, default=0.0, help='>0: HCL-style (Robinson et al., 2021) embedding-similarity negative weighting with concentration beta')

    args = parser.parse_args()
    os.environ['FON_CLUSTER_NORM'] = args.cluster_norm
    
    print("Dataset:", args.dataset)
    print("Arguments:", str(args))
    if args.loader == 'forecast_csv':
        if args.clustering:
            if args.cluster_method == 'hierarchical':
                project_name = f"forecasting_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}{args.hierarchical_linkage}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
            else:
                project_name = f"forecasting_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
        else:
            project_name = f"forecasting_{args.seed}_{args.dataset}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
    else:
        if args.clustering:
            if args.cluster_method == 'hierarchical':
                project_name = f"{args.loader}_{args.dataset}_{args.seed}_{args.num_cluster}_{args.cluster_method}{args.hierarchical_linkage}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
            else:
                project_name = f"{args.loader}_{args.dataset}_{args.seed}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
        else:
            project_name = f"{args.loader}_{args.dataset}_{args.seed}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
        
    if args.tau_inst > 0 or args.tau_temp > 0:
        project_name += f"_softclt_ti{args.tau_inst:g}_tt{args.tau_temp:g}"
    if args.hcl_beta > 0:
        project_name += f"_hcl{args.hcl_beta:g}"
    if args.cluster_norm != 'instance':
        project_name += f"_norm{args.cluster_norm}"
    args.project_name = project_name
    
    device = init_dl_program(args.gpu, seed=args.seed, max_threads=args.max_threads)
    
    print('Loading data... ', end='')
    if args.loader == 'UCR':
        task_type = 'classification'
        train_data, train_labels, valid_data, valid_labels, test_data, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = datautils.load_UCR(args.dataset, args.num_cluster, args.clustering, args.validation, args.cluster_method, args.weighting_method, args.distance_metric, args.hierarchical_linkage)
            
        if args.random_distance:
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
            loss_weight_matrix = loss_weight_matrix / loss_weight_matrix.mean(axis=1, keepdims=True)
        
    elif args.loader == 'UEA':
        task_type = 'classification' 
        train_data, train_labels, valid_data, valid_labels, test_data, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = datautils.load_UEA(args.dataset, args.num_cluster, args.clustering, args.validation, args.cluster_method, args.weighting_method, args.distance_metric, args.hierarchical_linkage)
        
        if args.random_distance:
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
            loss_weight_matrix = loss_weight_matrix / loss_weight_matrix.mean(axis=1, keepdims=True)        
        
    elif args.loader == 'forecast_csv':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, loss_weight_matrix, scaled_data, og_cluster_labels = datautils.load_forecast_csv(args.dataset, args.num_cluster, args.clustering, args.cluster_method, args.weighting_method, args.distance_metric, args.hierarchical_linkage)
        
        if args.random_distance:
            np.random.seed(args.random_distance_seed)
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
            
        train_data = data[:, train_slice]
        
    else:
        raise ValueError(f"Unknown loader {args.loader}.")
    print('done')
    
    config = dict(
        batch_size=args.batch_size,
        lr=args.lr,
        output_dims=args.repr_dims,
        max_train_length=args.max_train_length
    )
    
    if args.save_every is not None:
        unit = 'epoch' if args.epochs is not None else 'iter'
        config[f'after_{unit}_callback'] = save_checkpoint_callback(args.save_every, unit)
        run_dir = 'training/' + args.dataset + '__' + name_with_datetime(args.run_name)
        os.makedirs(run_dir, exist_ok=True)
    
    t = time.time()
    
    if args.clustering:
        model = TS2Vec(
            input_dims=train_data.shape[-1]-1, # the last channel holds the cluster labels
            device=device,
            clustering = args.clustering,
            task_type = task_type,
            iter_times = args.iter_times,
            **config
        )
    else:
        model = TS2Vec(
            input_dims=train_data.shape[-1],
            device=device,
            clustering = args.clustering,
            task_type = task_type,
            iter_times = args.iter_times,
            **config
        )
        
    # ---------------- SoftCLT ----------------
    soft_mat = None
    if args.softclt_precompute or args.tau_inst > 0:
        import softclt_utils
        cache_path = softclt_utils.cache_path(args.softclt_cache, args.loader, args.dataset)
    if args.softclt_precompute:
        # Compute the DTW similarity matrix on exactly the rows fit() trains on, save it, and exit.
        x_for_dtw = train_data[..., :-1] if args.clustering else train_data
        model.fit(x_for_dtw, loss_weight_matrix, n_epochs=args.epochs, n_iters=args.iters,
                  prepared_hook=lambda prepared: softclt_utils.compute_and_save_sim(prepared, cache_path))
        print('Finished.')
        sys.exit(0)
    if args.tau_inst > 0:
        assert task_type == 'classification', 'SoftCLT soft instance CL is only defined for classification here'
        soft_mat = softclt_utils.soft_assignments(np.load(cache_path), args.tau_inst, alpha=0.5)

    loss_log, loss = model.fit(
        train_data,
        loss_weight_matrix,
        n_epochs=args.epochs,
        n_iters=args.iters,
        verbose=True,
        soft_mat=soft_mat,
        tau_temp=args.tau_temp,
        hcl_beta=args.hcl_beta
)
    
    t = time.time() - t
    print(f"\nTraining time: {datetime.timedelta(seconds=t)}\n")
    
    if args.validation:
        if task_type == 'classification':
            
            out, eval_res = tasks.eval_classification(model, train_data, train_labels, valid_data, valid_labels, args.clustering, eval_protocol='svm')
            tasks.classification_result_to_csv(task_type, args.project_name, args.save_path, eval_res, args.random_distance, args.random_distance_seed, args.validation, train_time = datetime.timedelta(seconds=t), iter_times = args.iter_times)
        
        if task_type == 'forecasting':
            
            print("validation")
            out, eval_res = tasks.eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, args.clustering, args.validation)
            tasks.forecast_result_to_csv(task_type, args.project_name, args.dataset, args.save_path, pred_lens, eval_res, args.random_distance, args.random_distance_seed, args.validation, args.iter_times, train_time = datetime.timedelta(seconds=t))
            

    if args.eval:
        if task_type == 'classification':
            
            out, eval_res = tasks.eval_classification(model, train_data, train_labels, test_data, test_labels, args.clustering, eval_protocol='svm')
            if args.save_repr:
                save_test_repr(model, test_data, test_labels, args.clustering, args.project_name, args.repr_save_dir)
            tasks.classification_result_to_csv(task_type, args.project_name, args.save_path, eval_res, args.random_distance, args.random_distance_seed, args.validation ,train_time = datetime.timedelta(seconds=t), iter_times = args.iter_times)
            
        elif task_type == 'forecasting':
            out, eval_res = tasks.eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, args.clustering, args.validation)
            tasks.forecast_result_to_csv(task_type, args.project_name, args.dataset, args.save_path, pred_lens, eval_res, args.random_distance, args.random_distance_seed, args.validation, args.iter_times,train_time = datetime.timedelta(seconds=t))
            
        print('Evaluation result:', eval_res)
    # save the cluster labels and the z-normalised clustering data
    labels_path = os.path.join(args.save_path, args.project_name + "_labels.npy")
    scaled_data_path = os.path.join(args.save_path, args.project_name +  "_scaled_data.npy")
    np.save(labels_path, og_cluster_labels)
    np.save(scaled_data_path, scaled_data)
    print("Finished.")
