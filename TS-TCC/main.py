import torch

import os
import numpy as np
from datetime import datetime
import argparse
import sys
from utils import _logger, set_requires_grad, copy_Files
from dataloader.dataloader import data_generator
from trainer.trainer import Trainer, model_evaluate
from models.TC import TC
from models.model import base_Model
import pandas as pd
import random

# Args selections
start_time = datetime.now()


parser = argparse.ArgumentParser()

######################## Model parameters ########################
home_dir = os.getcwd()
parser.add_argument('--experiment_description', default='UCR', type=str,
                    help='Experiment Description')
parser.add_argument('--run_description', default='run1', type=str,
                    help='Experiment Description')
parser.add_argument('--seed', default=42, type=int,
                    help='seed value')
parser.add_argument('--clustering', default=0, type=int,
                    help='Do clustering or not')
parser.add_argument('--num_cluster', default=5, type=int,
                    help='# of cluster')
parser.add_argument('--training_mode', default='supervised', type=str,
                    help='Modes of choice: random_init, supervised, self_supervised, fine_tune, train_linear')
parser.add_argument('--selected_dataset', default='UCR', type=str,
                    help='Dataset of choice: UCR, UEA, sleepEDF, HAR, Epilepsy, pFD')
parser.add_argument('--dataset_name', default='Yoga', type=str,
                    help='Specific dataset name in UCR or UEA')
parser.add_argument('--logs_save_dir', default='experiments_logs', type=str,
                    help='saving directory')
parser.add_argument('--device', default='cuda', type=str,
                    help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str,
                    help='Project home directory')

parser.add_argument('--validation', default=1, type=int,
                    help='Do validation or not')

parser.add_argument('--cluster_method', type=str, default='kmeans')
# --- SoftCLT: official CA-TCC auxiliary soft losses; tau_inst=0 and tau_temp=0 keep plain TS-TCC ---
parser.add_argument('--tau_inst', type=float, default=0.0)
parser.add_argument('--tau_temp', type=float, default=0.0)
parser.add_argument('--lambda_soft', type=float, default=0.5, help='CA-TCC lambda_ (instance vs temporal)')
parser.add_argument('--lambda_aux', type=float, default=0.5, help='CA-TCC lambda_aux (weight of the SoftCLT loss)')
parser.add_argument('--softclt_cache', type=str, default='softclt_cache')
parser.add_argument('--softclt_precompute', type=int, default=0, help='1: only compute and cache the DTW matrix')
parser.add_argument('--results_dir', type=str, default=None, help='result CSV folder (default ./results/tstcc/<bench>)')
parser.add_argument('--weighting_method', type=str, default='original')
parser.add_argument('--distance_metric', type=str, default='euclidean')

parser.add_argument('--dbscan_eps', type=float, default=0.5, help='kept only for the names of the output files')
parser.add_argument('--dbscan_minsample', type=int, default=5, help='kept only for the names of the output files')

args = parser.parse_args()

device = torch.device(args.device)
experiment_description = args.experiment_description
data_type = args.selected_dataset
method = 'TS-TCC'
training_mode = args.training_mode
run_description = args.run_description
clustering = args.clustering

logs_save_dir = args.logs_save_dir
os.makedirs(logs_save_dir, exist_ok=True)

exec(f'from config_files.{data_type}_Configs import Config as Configs')
configs = Configs()

# ##### fix random seeds for reproducibility ########
SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
#####################################################

experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description, training_mode + f"_seed_{SEED}")
os.makedirs(experiment_log_dir, exist_ok=True)

# Logging
log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
logger = _logger(log_file_name)
logger.debug("=" * 45)
logger.debug(f'Dataset: {data_type}')
logger.debug(f'Method:  {method}')
logger.debug(f'Mode:    {training_mode}')
logger.debug("=" * 45)

# Load datasets
data_path = f"./data/{data_type}/{args.dataset_name}"

train_dl, valid_dl, test_dl, labels, scaled_data = data_generator(data_path, 
                                                configs, 
                                                args.clustering, 
                                                args.num_cluster,
                                                training_mode, 
                                                args.selected_dataset,
                                                args.cluster_method,
                                                args.weighting_method,
                                                args.distance_metric,
                                                return_index=(args.tau_inst > 0 or args.tau_temp > 0))
logger.debug("Data loaded ...")

soft = None
if (args.tau_inst > 0 or args.tau_temp > 0 or args.softclt_precompute) and training_mode == "self_supervised":
    import softclt_utils
    xs = train_dl.dataset.x_data
    xs = xs[:, :-1] if args.clustering else xs          # drop the appended cluster-label channel
    xs = xs.permute(0, 2, 1).cpu().numpy()             # N x T x C
    cp = softclt_utils.cache_path(args.softclt_cache, 'TSTCC_' + args.selected_dataset, args.dataset_name)
    if args.softclt_precompute:
        softclt_utils.compute_and_save_sim(xs, cp); sys.exit(0)
    sl = None
    if args.tau_inst > 0:
        sim = np.load(cp); assert sim.shape[0] == xs.shape[0], (sim.shape, xs.shape)
        sl = torch.tensor(softclt_utils.soft_assignments(sim, args.tau_inst, alpha=0.5), dtype=torch.float32, device=device)
    soft = dict(soft_labels=sl, tau_temp=args.tau_temp, lambda_=args.lambda_soft, lambda_aux=args.lambda_aux)
    logger.debug(f"SoftCLT on: tau_inst={args.tau_inst} tau_temp={args.tau_temp}")

# Load Model
model = base_Model(configs, args.selected_dataset, args.dataset_name).to(device)
temporal_contr_model = TC(configs, args.selected_dataset, args.dataset_name, device, args.clustering).to(device)
if training_mode == "fine_tune":
    # load saved model of this experiment
    load_from = os.path.join(os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}", "saved_models"))
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

if training_mode == "train_linear" or "tl" in training_mode:
    load_from = os.path.join(os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}", "saved_models"))
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()

    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

    # delete these parameters (Ex: the linear layer at the end)
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    set_requires_grad(model, pretrained_dict, requires_grad=False)  # Freeze everything except last layer.

if training_mode == "random_init":
    model_dict = model.state_dict()

    # delete all the parameters except for logits
    del_list = ['logits']
    pretrained_dict_copy = model_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del model_dict[i]
    set_requires_grad(model, model_dict, requires_grad=False)  # Freeze everything except last layer.


model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2), weight_decay=3e-4)
temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2), weight_decay=3e-4)

if training_mode == "self_supervised":  # to do it only once
    copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)

# Trainer
Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device, logger, configs, experiment_log_dir, training_mode, clustering, soft)

folder_path = args.results_dir or f"./results/tstcc/{args.selected_dataset}"
result_path = os.path.join(folder_path, "result.csv")
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
    
if args.validation:
    result_path = os.path.join(folder_path, "validation_result.csv")
else:
    result_path = os.path.join(folder_path, "testing_result.csv")

if clustering:
    method = f"{args.selected_dataset}_{args.dataset_name}_{args.seed}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
else:
    method = f"{args.selected_dataset}_{args.dataset_name}_{args.seed}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.dbscan_eps}_{args.dbscan_minsample}"
    
if args.tau_inst > 0 or args.tau_temp > 0:
    method += f"_softclt_ti{args.tau_inst:g}_tt{args.tau_temp:g}"

if training_mode == "self_supervised":
    # save the cluster labels and the z-normalised clustering data
    labels_path = os.path.join(folder_path, method + "_labels.npy")
    scaled_data_path = os.path.join(folder_path, method +  "_scaled_data.npy")
    np.save(labels_path, labels)
    np.save(scaled_data_path, scaled_data)

if training_mode != "self_supervised":
    # Validation
    if args.validation:
        outs = model_evaluate(model, temporal_contr_model, valid_dl, device, training_mode)
        total_loss, total_acc, pred_labels, true_labels = outs

        if not os.path.exists(result_path):
            results = pd.DataFrame({'Method': [method], "ACC": [total_acc.item()], "Time": [datetime.now()-start_time]})
            results.to_csv(result_path)

        else:
            past = pd.read_csv(result_path, index_col=0)
            now = pd.DataFrame({'Method': [method], "ACC": [total_acc.item()], "Time": [datetime.now()-start_time]})
            results = pd.concat([past, now], ignore_index=True)
            results.to_csv(result_path)
                
    # Testing
    else:
        outs = model_evaluate(model, temporal_contr_model, test_dl, device, training_mode)
        total_loss, total_acc, pred_labels, true_labels = outs

        if not os.path.exists(result_path):
            results = pd.DataFrame({'Method': [method], "ACC": [total_acc.item()], "Time": [datetime.now()-start_time]})
            results.to_csv(result_path)

        else:
            past = pd.read_csv(result_path, index_col=0)
            now = pd.DataFrame({'Method': [method], "ACC": [total_acc.item()], "Time": [datetime.now()-start_time]})
            results = pd.concat([past, now], ignore_index=True)
            results.to_csv(result_path)
            
    labels_path = os.path.join(folder_path, method + "_labels.npy")
    scaled_data_path = os.path.join(folder_path, method +  "_scaled_data.npy")
    np.save(labels_path, labels)
    np.save(scaled_data_path, scaled_data)

logger.debug(f"Training time is : {datetime.now()-start_time}")


