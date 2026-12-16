# Limit BLAS/OpenMP threads; must run before numpy/torch are imported
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import argparse
import sys
import time
import datetime
from timesurl import TimesURL
import tasks
import datautils
from utils import init_dl_program, name_with_datetime


def save_test_repr(model, test_data, test_labels, project_name, repr_save_dir):
    if repr_save_dir is None:
        raise ValueError('--repr_save_dir must be provided when --save_repr=1')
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
    parser.add_argument('--dataset', help='The dataset name')
    parser.add_argument('--run_name', default= 'run_1', help='The folder name used to save model, output and evaluation metrics. This can be set to any word')
    parser.add_argument('--task', help='forecasting, classification')
    parser.add_argument('--save_path', type = str, default="./results",help='The save path')
    parser.add_argument('--loader', type=str, required=True, help='The data loader used to load the experimental data. This can be set to UCR, UEA, or forecast_csv')
    parser.add_argument('--gpu', type=int, default=0, help='The gpu no. used for training and inference (defaults to 0)')
    parser.add_argument('--batch-size', type=int, default=16, help='The batch size (defaults to 8)')
    parser.add_argument('--lr', type=float, default=0.0001, help='The learning rate (defaults to 0.001)')
    parser.add_argument('--repr-dims', type=int, default=320, help='The representation dimension (defaults to 320)')
    parser.add_argument('--max-train-length', type=int, default=3000, help='For sequence with a length greater than <max_train_length>, it would be cropped into some sequences, each of which has a length less than <max_train_length> (defaults to 3000)')
    parser.add_argument('--iters', type=int, default=None, help='The number of iterations')
    parser.add_argument('--epochs', type=int, default=None, help='The number of epochs')
    parser.add_argument('--save-every', type=int, default=None, help='Save the checkpoint every <save_every> iterations/epochs')
    parser.add_argument('--seed', type=int, default=42, help='The random seed')
    parser.add_argument('--max-threads', type=int, default=None, help='The maximum allowed number of threads used by this process')
    parser.add_argument('--eval', action="store_true", help='Whether to perform evaluation after training')
    parser.add_argument('--sgd', action="store_true", help='Use SGD instead of AdamW (with a cosine learning-rate schedule)')
    parser.add_argument('--load_tp', action="store_true", help='Append the timestamp channel (always enabled)')
    parser.add_argument('--temp', type=float, default=1.0,)
    parser.add_argument('--lmd', type=float, default=1.0, help='weight of the contrastive loss relative to the time reconstruction loss (1.0 in the paper)')
    # SoftCLT: tau_inst / tau_temp = 0 keep the original TimesURL loss
    parser.add_argument('--tau_inst', type=float, default=0.0)
    parser.add_argument('--tau_temp', type=float, default=0.0)
    parser.add_argument('--softclt_cache', type=str, default='softclt_cache')
    parser.add_argument('--softclt_precompute', type=int, default=0)
    parser.add_argument('--segment_num', type=int, default=3,
                        help='number of time interval segment to mask, default: 3 time intervals')
    parser.add_argument('--mask_ratio_per_seg', type=float, default=0.05,
                        help='fraction of the sequence length to mask for each time interval, deafult: 0.05 * seq_len to be masked for each of the time interval')
    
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
    
    args = parser.parse_args()
    
    print("Dataset:", args.dataset)
    print("Arguments:", str(args))
    
    device = init_dl_program(args.gpu, seed=args.seed, max_threads=args.max_threads, deterministic=True)

    args.load_tp = True

    if args.clustering:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
    else:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
    
    if args.tau_inst > 0 or args.tau_temp > 0:
        project_name += f"_softclt_ti{args.tau_inst:g}_tt{args.tau_temp:g}"
    print('Loading data... ', end='')

    if args.loader == 'UCR':
        task_type = 'classification'
        train_data, train_labels, test_data, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = datautils.load_UCR(args.dataset, args.num_cluster, args.clustering, args.validation, args.cluster_method, args.weighting_method, args.distance_metric,load_tp = args.load_tp)
        if args.validation:
            # loading twice is kept: generate_mask draws from Python's RNG, so this keeps the random stream of the experiments
            train_data, train_labels, test_data, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = datautils.load_UCR(args.dataset, args.num_cluster, args.clustering, args.validation, args.cluster_method, args.weighting_method, args.distance_metric, load_tp = args.load_tp)
            
        if args.random_distance:
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
            loss_weight_matrix = loss_weight_matrix / loss_weight_matrix.mean(axis=1, keepdims=True)
        
    elif args.loader == 'UEA':
        task_type = 'classification' 
        train_data, train_labels, test_data, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = datautils.load_UEA(args.dataset, args.num_cluster, args.clustering, args.validation, args.cluster_method, args.weighting_method, args.distance_metric, load_tp = args.load_tp)
        
        if args.random_distance:
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
            loss_weight_matrix = loss_weight_matrix / loss_weight_matrix.mean(axis=1, keepdims=True)        
        
    elif args.loader == 'forecast_csv':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, loss_weight_matrix, scaled_data, og_cluster_labels = datautils.load_forecast_csv(args.dataset, args.num_cluster, args.clustering, args.cluster_method, args.weighting_method, args.distance_metric, load_tp = args.load_tp)

        if args.random_distance:
            np.random.seed(args.random_distance_seed)
            loss_weight_matrix = np.random.random(loss_weight_matrix.shape)
        train_data = {'x': data['x'][:, train_slice], 'mask': data['mask'][:, train_slice]}

    else:
        raise ValueError(f"Unknown loader {args.loader}.")

    args.task_type = task_type
    print('done')

    config = dict(
        batch_size=args.batch_size,
        lr=args.lr,
        sgd=args.sgd,
        output_dims=args.repr_dims,
        max_train_length=args.max_train_length,
        args=args
    )
    
    if args.save_every is not None:
        unit = 'epoch' if args.epochs is not None else 'iter'
        config[f'after_{unit}_callback'] = save_checkpoint_callback(args.save_every, unit)
        run_dir = 'training/' + args.dataset + '__' + name_with_datetime(args.run_name)
        os.makedirs(run_dir, exist_ok=True)
    
    t = time.time()
    
    if args.clustering:
        model = TimesURL(
            input_dims=train_data['x'].shape[-1] - (1 if args.load_tp else 0) -1,
            device=device,
            **config
        )
    else:
        model = TimesURL(
            input_dims=train_data['x'].shape[-1] - (1 if args.load_tp else 0),
            device=device,
            **config
        )
        
    soft_mat = None
    if args.tau_inst > 0 or args.softclt_precompute:
        import softclt_utils
        cp = softclt_utils.cache_path(args.softclt_cache, 'TimesURL_' + args.loader, args.dataset)
        if args.softclt_precompute:
            model.fit(train_data, loss_weight_matrix, n_epochs=args.epochs, n_iters=args.iters, temp=args.temp,
                      prepared_hook=lambda x: softclt_utils.compute_and_save_sim(x, cp))
            sys.exit(0)
        soft_mat = softclt_utils.soft_assignments(np.load(cp), args.tau_inst, alpha=0.5)
    loss_log = model.fit(
        train_data,
        loss_weight_matrix,
        n_epochs=args.epochs,
        n_iters=args.iters,
        verbose=True,
        is_scheduler=True if args.sgd else False,
        temp=args.temp,
        soft_mat=soft_mat, tau_temp=args.tau_temp
    )

    t = time.time() - t
    print(f"\nTraining time: {datetime.timedelta(seconds=t)}\n")
    
    if args.eval:
        if task_type == 'classification':
            out, eval_res = tasks.eval_classification(model, train_data, train_labels, test_data, test_labels, args.clustering, eval_protocol='svm')
            if args.save_repr:
                save_test_repr(model, test_data, test_labels, project_name, args.repr_save_dir)
            tasks.classification_result_to_csv(task_type, args.loader, project_name, args.save_path, eval_res, args.random_distance, args.random_distance_seed, args.validation ,train_time = datetime.timedelta(seconds=t))
            
        elif task_type == 'forecasting':
            out, eval_res = tasks.eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols, args.clustering)
            tasks.forecast_result_to_csv(task_type, project_name, args.dataset, args.save_path, pred_lens, eval_res, args.random_distance, args.random_distance_seed, args.validation, train_time = datetime.timedelta(seconds=t))

        print('Evaluation result:', eval_res)

    print("Finished.")
