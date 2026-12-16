# Limit BLAS/OpenMP threads; must run before numpy/torch are imported
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import time
import torch
import argparse
import warnings
import numpy as np
import pandas as pd
from data.dataset_preprocessing_classification import UEA_resample, UCR_resample
from MFCLR import MF_CLR
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, f1_score, recall_score
from clustering import get_k_means_cluster_pos_dist
import random

warnings.filterwarnings('ignore')
abs_path = os.path.dirname(os.path.realpath(__file__))


UEA_encoding_dict = {
    "ArticularyWordRecognition" : (24, [3, 6, 9]),
    "AtrialFibrillation" : (40, [1, 2]),
    "BasicMotions" : (25, [3, 6]),
    "CharacterTrajectories" : (30, [2, 3]),
    "Cricket" : (133, [3, 6]),
    "DuckDuckGeese" : (30, [500, 1000, 1345]),
    "EigenWorms" : (562, [3, 6]),
    "Epilepsy" : (34, [2, 3]),
    "EthanolConcentration" : (103, [2, 3]), 
    "ERing" : (13, [2, 4]), 
    "FaceDetection" : (20, [72, 144]), 
    "FingerMovements" : (16, [19, 28]), 
    "HandMovementDirection" : (40, [5, 8, 10]), 
    "Handwriting" : (30, [2, 3]), 
    "Heartbeat" : (45, [21, 41, 61]), 
    "InsectWingbeat" : (10, [100, 200]), 
    "JapaneseVowels" : (7, [6, 12]), 
    "Libras" : (15, [1, 2]), 
    "LSST" : (12, [2, 4, 6]), 
    "MotorImagery" : (100, [16, 32, 48, 64]), 
    "NATOPS" : (10, [12, 24]), 
    "PenDigits" : (4, [1, 2]), 
    "PEMS-SF" : (24, [321, 642, 963]), 
    "PhonemeSpectra" : (31, [6, 11]), 
    "RacketSports" : (30, [3, 6]), 
    "SelfRegulationSCP1" : (112, [2, 6]), 
    "SelfRegulationSCP2" : (144, [2, 7]), 
    "SpokenArabicDigits" : (31, [6, 13]), 
    "StandWalkJump" : (50, [2, 4]), 
    "UWaveGestureLibrary" : (21, [1, 2, 3]), 
}

UCR_encoding_dict = {
    # A
    "ACSF1": (146, [1]),
    "Adiac": (88, [1]),
    "AllGestureWiimoteX": (50, [1]),
    "AllGestureWiimoteY": (50, [1]),
    "AllGestureWiimoteZ": (50, [1]),
    "ArrowHead": (251, [1]),

    # B
    "Beef": (235, [1]),
    "BeetleFly": (256, [1]),
    "BirdChicken": (256, [1]),
    "BME": (64, [1]),

    # C
    "Car": (577, [1]),
    "CBF": (64, [1]),
    "ChlorineConcentration": (83, [1]),
    "Chinatown": (12, [1]),
    "CinCECGTorso": (149, [1]),
    "Coffee": (143, [1]),
    "Computers": (180, [1]),
    "CricketX": (150, [1]),
    "CricketY": (150, [1]),
    "CricketZ": (150, [1]),
    "Crop": (23, [1]),

    # D
    "DiatomSizeReduction": (86, [1]),
    "DistalPhalanxOutlineAgeGroup": (20, [1]),
    "DistalPhalanxOutlineCorrect": (20, [1]),
    "DistalPhalanxTW": (20, [1]),
    "DodgerLoopDay": (72, [1]),
    "DodgerLoopGame": (72, [1]),
    "DodgerLoopWeekend": (72, [1]),

    # E
    "Earthquakes": (256, [1]),
    "ECG200": (24, [1]),
    "ECG5000": (35, [1]),
    "ECGFiveDays": (34, [1]),
    "ElectricDevices": (24, [1]),
    "EOGHorizontalSignal": (315, [1]),
    "EOGVerticalSignal": (315, [1]),
    "EthanolLevel": (469, [1]),

    # F
    "FaceFour": (88, [1]),
    "FaceAll": (33, [1]),
    "FacesUCR": (33, [1]),
    "FiftyWords": (68, [1]),
    "Fish": (115, [1]),
    "FordA": (125, [1]),
    "FordB": (125, [1]),
    "FreezerRegularTrain": (75, [1]),
    "FreezerSmallTrain": (75, [1]),
    "Fungi": (50, [1]),

    # G
    "GestureMidAirD1": (90, [1]),
    "GestureMidAirD2": (90, [1]),
    "GestureMidAirD3": (90, [1]),
    "GesturePebbleZ1": (115, [1]),
    "GesturePebbleZ2": (115, [1]),
    "GunPoint": (37, [1]),
    "GunPointAgeSpan": (37, [1]),
    "GunPointMaleVersusFemale": (37, [1]),
    "GunPointOldVersusYoung": (37, [1]),

    # H
    "Ham": (109, [1]),
    "HandOutlines": (625, [1]),
    "Haptics": (277, [1]),
    "Herring": (128, [1]),
    "HouseTwenty": (500, [1]),

    # I
    "InlineSkate": (455, [1]),
    "InsectEPGRegularTrain": (150, [1]),
    "InsectEPGSmallTrain": (150, [1]),
    "InsectWingbeatSound": (64, [1]),
    "ItalyPowerDemand": (6, [1]),

    # L
    "LargeKitchenAppliances": (180, [1]),
    "Lightning2": (159, [1]),
    "Lightning7": (79, [1]),

    # M
    "Mallat": (256, [1]),
    "Meat": (112, [1]),
    "MedicalImages": (25, [1]),
    "MelbournePedestrian": (6, [1]),
    "MiddlePhalanxOutlineAgeGroup": (20, [1]),
    "MiddlePhalanxOutlineCorrect": (20, [1]),
    "MiddlePhalanxTW": (20, [1]),
    "MixedShapesRegularTrain": (256, [1]),
    "MixedShapesSmallTrain": (256, [1]),
    "MoteStrain": (21, [1]),

    # N
    "NonInvasiveFetalECGThorax1": (375, [1]),
    "NonInvasiveFetalECGThorax2": (375, [1]),

    # O
    "OliveOil": (143, [1]),
    "OSULeaf": (107, [1]),

    # P
    "PhalangesOutlinesCorrect": (20, [1]),
    "Phoneme": (256, [1]),
    "PickupGestureWiimoteZ": (90, [1]),
    "PigAirwayPressure": (500, [1]),
    "PigArtPressure": (500, [1]),
    "PigCVP": (500, [1]),
    "PLAID": (334, [1]),
    "Plane": (36, [1]),
    "PowerCons": (36, [1]),
    "ProximalPhalanxOutlineAgeGroup": (20, [1]),
    "ProximalPhalanxOutlineCorrect": (20, [1]),
    "ProximalPhalanxTW": (20, [1]),

    # R
    "RefrigerationDevices": (180, [1]),
    "Rock": (707, [1]),

    # S
    "ScreenType": (180, [1]),
    "SemgHandGenderCh2": (375, [1]),
    "SemgHandMovementCh2": (375, [1]),
    "SemgHandSubjectCh2": (375, [1]),
    "ShakeGestureWiimoteZ": (97, [1]),
    "ShapeletSim": (125, [1]),
    "ShapesAll": (128, [1]),
    "SmallKitchenAppliances": (180, [1]),
    "SmoothSubspace": (4, [1]),
    "SonyAIBORobotSurface1": (70, [1]),
    "SonyAIBORobotSurface2": (65, [1]),
    "StarLightCurves": (256, [1]),
    "Strawberry": (59, [1]),
    "SwedishLeaf": (32, [1]),
    "Symbols": (99, [1]),
    "SyntheticControl": (15, [1]),

    # T
    "ToeSegmentation1": (69, [1]),
    "ToeSegmentation2": (86, [1]),
    "Trace": (69, [1]),
    "TwoLeadECG": (27, [1]),
    "TwoPatterns": (32, [1]),

    # U
    "UMD": (37, [1]),
    "UWaveGestureLibraryAll": (236, [1]),
    "UWaveGestureLibraryX": (79, [1]),
    "UWaveGestureLibraryY": (79, [1]),
    "UWaveGestureLibraryZ": (79, [1]),

    # W
    "Wafer": (38, [1]),
    "Wine": (59, [1]),
    "WordSynonyms": (68, [1]),
    "Worms": (225, [1]),
    "WormsTwoClass": (225, [1]),

    # Y
    "Yoga": (107, [1]),
}

class Public_Dataset_Classification():

    def __init__(self, args):
        assert args.encoding in ["whole", "cut", "slide"]
        args = args
        self.clustering = args.clustering
        self.clr_method = args.method
        self.epoch = args.epochs
        self.dataset = args.dataset
        self.main_dataset = args.main_dataset
        if self.main_dataset == 'UCR':
            self.enc_len = UCR_encoding_dict[args.dataset][0]
            self.grain_split_list = UCR_encoding_dict[args.dataset][1]
        elif self.main_dataset == 'UEA':
            self.enc_len = UEA_encoding_dict[args.dataset][0]
            self.grain_split_list = UEA_encoding_dict[args.dataset][1]
            
        if isinstance(self.grain_split_list, (list, tuple)) and len(self.grain_split_list) == 1:
            g = int(self.grain_split_list[0])
            self.grain_split_list = [g, g]

        self.total_dim = self.grain_split_list[-1]
        self.encoding = args.encoding
        self.training = args.is_training
        self.saving = args.save
        self.learning_rate = args.lr
        self.projector_dim = args.ph_dim
        self.batch_size = args.batch_size
        self.save_repr = int(getattr(args, 'save_repr', 0))
        self.repr_save_dir = getattr(args, 'repr_save_dir', None)
        if self.saving is True:
            model_file = self.clr_method.replace("-","")
            os.makedirs(f"results/models/{model_file}/", exist_ok=True)
        if args.use_gpu is False:
            self.device = 'cpu'
        else:
            self.device = 'cuda'
        self.output_dims = args.out_dim
        self.hidden_dims = args.hidden_dim
        self.depth = args.depth
    

    def normalisation(self, inputArray, meanlist= None, stdlist= None):
        if meanlist is None and stdlist is None :
            meanlist, stdlist = [], []
            normalised_array = []
            for j in range(inputArray.shape[1]):
                normalised_array.append((inputArray[:, j] - np.mean(inputArray[:, j])) / np.std(inputArray[:, j]))
                meanlist.append(np.mean(inputArray[:, j]))
                stdlist.append(np.std(inputArray[:, j]))
            return np.array(normalised_array).transpose(1, 0, 2), meanlist, stdlist
        else :
            normalised_array = []
            for j in range(inputArray.shape[1]):
                normalised_array.append((inputArray[:, j] - meanlist[j]) / stdlist[j])
            return np.array(normalised_array).transpose(1, 0, 2), meanlist, stdlist
    

    def data_split(self, data_array_norm, _method= "slide"):
        # input [N, T, D]
        # return [sample, subseq, T, D]
        assert _method in ["slide", "cut"]
        if _method == "cut" :
            cut_rows = int(np.floor(data_array_norm.shape[1] / self.enc_len)) * self.enc_len
            data_array_norm = data_array_norm[ : , -cut_rows : , : ]
            win_num = int(data_array_norm.shape[1] // self.enc_len)
            split_data = np.apply_along_axis(lambda x : np.split(x, win_num), 1, data_array_norm)
            return split_data
        elif _method == "slide" :
            win_num = data_array_norm.shape[1] - self.enc_len + 1
            split_data = np.apply_along_axis(lambda x : [x[i : i + self.enc_len] for i in range(win_num)], 1, data_array_norm)
            return split_data
    

    def MFCLR_encoding(self, data_array_encode, test_array, loss_weight_matrix):
        ori_shape = data_array_encode.shape
        print("original input size : ", ori_shape)
        if self.encoding != "whole" :
            data_array_encode = data_array_encode.reshape(
                data_array_encode.shape[0] * data_array_encode.shape[1],
                data_array_encode.shape[2],
                data_array_encode.shape[3],
            )
        print("encoding input size : ", data_array_encode.shape)
        
        model = MF_CLR(
            input_dims= self.grain_split_list[0], 
            grain_split= self.grain_split_list, 
            total_dim= self.total_dim,
            output_dims= self.output_dims,
            hidden_dims= self.hidden_dims,
            depth= self.depth,
            ph_dim= self.projector_dim,
            device= self.device,
            batch_size= self.batch_size,
            lr= self.learning_rate,
            clustering = self.clustering,
            task= "classification",
        )

        soft_mat = None   # SoftCLT
        if getattr(args, 'tau_inst', 0) > 0 or getattr(args, 'softclt_precompute', 0):
            import softclt_utils, sys as _sys
            _cp = softclt_utils.cache_path(args.softclt_cache, 'MFCLR_' + args.main_dataset, args.dataset)
            if args.softclt_precompute:
                model.fit(train_data=data_array_encode, n_epochs=self.epoch, weight_matrix=loss_weight_matrix,
                          prepared_hook=lambda x: softclt_utils.compute_and_save_sim(x, _cp))
                _sys.exit(0)
            soft_mat = softclt_utils.soft_assignments(np.load(_cp), args.tau_inst, alpha=0.5)
        loss_log = model.fit(
            train_data= data_array_encode,
            n_epochs= self.epoch,
            verbose= True,
            weight_matrix = loss_weight_matrix,
            soft_mat = soft_mat,
        )
        
        print('Fitting done !')
        
        padding = 0
        train_repr = model.encode(
            data_array_encode, 
            casual= False, 
            sliding_length= None, 
            sliding_padding= padding,
        )

        # replace NaN in the representations by 0
        if isinstance(train_repr, torch.Tensor):
            if torch.isnan(train_repr).any():
                print("Warning: NaN detected in train_repr after encoding")
                print(f"NaN count: {torch.isnan(train_repr).sum().item()}")
                train_repr = torch.nan_to_num(train_repr, nan=0.0)
            
        else:
            if np.isnan(train_repr).any():
                print("Warning: NaN detected in train_repr after encoding")
                print(f"NaN count: {np.isnan(train_repr).sum()}")
                train_repr = np.nan_to_num(train_repr, nan=0.0)
        
        print("encoded train_repr.shape : ", train_repr.shape)
        if self.encoding != "whole" :
            train_repr = train_repr.reshape(ori_shape[0], ori_shape[1], train_repr.shape[1], -1)
            print("original train_repr.shape : ", train_repr.shape)
        train_repr = train_repr.reshape(train_repr.shape[0], -1)
        print("train_repr.shape : ", train_repr.shape)

        if self.encoding == "whole" :
            test_repr = model.encode(test_array)
            test_repr = test_repr.reshape(test_repr.shape[0], -1)
        else :
            test_encode = self.data_split(test_array, "cut")
            test_ori_shape = test_encode.shape
            test_encode = test_encode.reshape(
                test_encode.shape[0] * test_encode.shape[1],
                test_encode.shape[2],
                test_encode.shape[3],
            )
            test_repr = model.encode(test_encode)
            test_repr = test_repr.reshape(test_ori_shape[0], test_ori_shape[1], test_repr.shape[1], -1)
            test_repr = test_repr.reshape(test_repr.shape[0], -1)

        # NaN handling for test_repr
        if isinstance(test_repr, torch.Tensor):
            if torch.isnan(test_repr).any():
                print("Warning: NaN detected in test_repr after encoding")
                print(f"NaN count: {torch.isnan(test_repr).sum().item()}")
                test_repr = torch.nan_to_num(test_repr, nan=0.0)
        else:
            if np.isnan(test_repr).any():
                print("Warning: NaN detected in test_repr after encoding")
                print(f"NaN count: {np.isnan(test_repr).sum()}")
                test_repr = np.nan_to_num(test_repr, nan=0.0)

        print("test_repr.shape : ", test_repr.shape)

        return train_repr, test_repr


    def fit_svm(self, train_features, train_y, search=True, MAX_SAMPLES=10000):
        """Optimized SVM fitting with proper grid search"""
        
        assert train_features.shape[0] == train_y.shape[0], \
            f"Shape mismatch: {train_features.shape[0]} vs {train_y.shape[0]}"
        
        print(f"Original size: {train_features.shape}, {train_y.shape}")
        
        # subsample large training sets
        if train_features.shape[0] > MAX_SAMPLES:
            try:
                split = train_test_split(
                    train_features, train_y,
                    train_size=MAX_SAMPLES, 
                    random_state=0, 
                    stratify=train_y
                )
            except ValueError:  # some classes are too small to stratify
                print("Warning: Cannot stratify, using random sampling")
                split = train_test_split(
                    train_features, train_y,
                    train_size=MAX_SAMPLES, 
                    random_state=0
                )
            train_features = split[0]
            train_y = split[2]
            print(f"Subsampled to: {train_features.shape}, {train_y.shape}")
        
        if not search:
            svm_clf = SVC(
                C=1.0, 
                kernel='rbf', 
                gamma='scale',
                probability=True,
                random_state=0
            )
            return svm_clf.fit(train_features, train_y)
        
        param_grid = {
            'C': [0.01, 0.1, 1, 10, 100],           
            'gamma': [0.001, 0.01, 0.1, 1]
        }
        # optional: MFCLR_SVM_GAMMA=scale replaces the gamma grid with sklearn's gamma='scale'
        # (1 / (n_features * X.var())) and keeps the same C grid.
        if os.environ.get('MFCLR_SVM_GAMMA', '') == 'scale':
            param_grid = {'C': [0.01, 0.1, 1, 10, 100], 'gamma': ['scale']}
        
        svm_clf = SVC(
            kernel='rbf',
            probability=True,
            random_state=0,
            cache_size=500
        )
        
        # try cv=3 first and lower it if a class has too few samples (3 -> 2 -> no grid search)
        for cv_splits in [3, 2, 1]:
            if cv_splits == 1:
                # GridSearchCV needs cv >= 2: fit with the default parameters
                print("Warning: cv=1, falling back to no grid search")
                svm_clf = SVC(
                    C=1.0, kernel='rbf', gamma='scale',
                    probability=True, random_state=0
                )
                svm_clf.fit(train_features, train_y)
                print("Fitted with default params (no grid search)")
                return svm_clf
            try:
                grid_search = GridSearchCV(
                    svm_clf,
                    param_grid,
                    cv=cv_splits,
                    n_jobs=6,
                    verbose=1,
                    scoring='accuracy'
                )
                grid_search.fit(train_features, train_y)
                print(f"Best params: {grid_search.best_params_}")
                print(f"Best score: {grid_search.best_score_:.4f}")
                return grid_search.best_estimator_
            except ValueError as e:
                if 'n_splits' in str(e):
                    print(f"Warning: cv={cv_splits} failed ({e}), retrying with cv={cv_splits-1}")
                    continue
                else:
                    raise
        
    def one_hot_encoding(self, X):
        X = [int(x) for x in X]
        n_values = np.max(X) + 1
        b = np.eye(n_values)[X]
        return b
    

    def cal_loss(self, pred_y, label_y, pred_y_prob, label_y_onehot):
        acc = accuracy_score(label_y, pred_y)
        precision = precision_score(label_y, pred_y, average='macro', )
        recall = recall_score(label_y, pred_y, average='macro', )
        F1 = f1_score(label_y, pred_y, average='macro')
        auc = roc_auc_score(label_y_onehot, pred_y_prob, average="macro", multi_class="ovr")
        prc = average_precision_score(label_y_onehot, pred_y_prob, average="macro")
        return acc, precision, recall, F1, auc, prc


    def classify(self):

        if self.main_dataset == 'UCR':
            train_x, train_y, valid_x, valid_y, test_x, test_y, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = UCR_resample(self.dataset,
                                                                                                                                                args.clustering, 
                                                                                                                                                args.num_cluster,
                                                                                                                                                args.validation, 
                                                                                                                                                args.cluster_method,
                                                                                                                                                args.weighting_method,
                                                                                                                                                args.distance_metric,)
        elif self.main_dataset == 'UEA':
            train_x, train_y, valid_x, valid_y, test_x, test_y, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = UEA_resample(self.dataset,
                                                                                                                                                args.clustering, 
                                                                                                                                                args.num_cluster,
                                                                                                                                                args.validation, 
                                                                                                                                                args.cluster_method,
                                                                                                                                                args.weighting_method,
                                                                                                                                                args.distance_metric,)
            
        print("resampled size : ", self.dataset)
        print(train_x.shape, train_y.shape, test_x.shape, test_y.shape)

        train_x_norm, train_mean, train_std = self.normalisation(train_x)
        test_x_norm, test_mean, test_std = self.normalisation(test_x)
        print("x train shape : ", train_x.shape)
        print("x train normalised shape : ", train_x_norm.shape)
        
        if args.clustering:
            cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(train_x_norm, 
                                                                                           args.distance_metric, 
                                                                                           args.num_cluster, 
                                                                                           args.cluster_method, 
                                                                                           args.weighting_method)
            og_cluster_labels = cluster_labels.copy()
            cluster_labels = cluster_labels.reshape(len(cluster_labels), 1, 1) # (ts, 1)
            # train.shape = (instance, ts, feature)
            cluster_labels = cluster_labels.repeat(train_x_norm.shape[1], axis = 1)
            train_x_norm = np.concatenate((train_x_norm, cluster_labels), axis = -1)
        
        if self.encoding == "whole" : data_array_enc = train_x_norm.copy()
        else : data_array_enc = self.data_split(train_x_norm, self.encoding)
        if self.clr_method == "MF-CLR" :
            train_repr, test_repr = self.MFCLR_encoding(data_array_enc, test_x_norm, loss_weight_matrix)
        else :
            raise ValueError('only --method MF-CLR is included in this repository')

        clf = self.fit_svm(train_repr, train_y)
        pred_y = clf.predict(test_repr)
        pred_y_prob = clf.predict_proba(test_repr)

        test_y_onehot = self.one_hot_encoding(test_y)

        acc, precision, recall, F1, auc, prc = self.cal_loss(pred_y, test_y, pred_y_prob, test_y_onehot)
        print('classification results : ', self.clr_method, self.dataset)
        print('Acc: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | AUROC: %.4f | AUPRC: %.4f' % (acc, precision, recall, F1, auc, prc))
        print()
        print()
        print()
        print()

        if self.save_repr:
            if self.repr_save_dir is None:
                raise ValueError('--repr_save_dir must be provided when --save_repr=1')
            cluster_count = args.num_cluster if args.clustering else 0
            project_name = f"classification_{args.seed}_{args.dataset}_{cluster_count}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
            out_dir = os.path.join(self.repr_save_dir, project_name)
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, 'test_repr.npy'), test_repr)
            np.save(os.path.join(out_dir, 'test_labels.npy'), test_y)
            print(f'Saved test representations to {out_dir}')

        return acc, precision, recall, F1, auc, prc


def classification_result_to_csv(method_name, main_dataset, path, eval_res, random_distance, random_distance_seed, validation, train_time):
    """
    eval_res: dict -> acc, auprc
    """
        
    result_dir = os.path.join(path, )
    
    if validation:
        result_dir = os.path.join(path, "validation")
    
    os.makedirs(result_dir, exist_ok=True)
    
    if random_distance:
        result_file = f"{main_dataset}_aaai_results_ablation_{random_distance_seed}.csv"
    elif validation:
        result_file = f"{main_dataset}_validation_results.csv"
    else:
        result_file = f"{main_dataset}_results.csv"
    
    result_path = os.path.join(result_dir, result_file)
    
    eval_res['Method'] = method_name
    eval_res['train_time'] = train_time
    
    # new or empty result file
    if not os.path.exists(result_path) or os.path.getsize(result_path) == 0:
        results = pd.DataFrame(pd.Series(eval_res)).T
        columns = ['Method', 'acc', 'auprc', 'auc','train_time']
        results = results[columns]
    else:
        try:
            past = pd.read_csv(result_path, index_col=0)
            current_result = pd.DataFrame(pd.Series(eval_res)).T
            results = pd.concat([past, current_result], ignore_index=True)
        except pd.errors.EmptyDataError:
            results = pd.DataFrame(pd.Series(eval_res)).T
            columns = ['Method', 'acc', 'auprc', 'auc','train_time']
            results = results[columns]
    
    results.to_csv(result_path)
        
    return results

if __name__ == "__main__" :

    parser = argparse.ArgumentParser()
    parser.add_argument('--is_training', type=bool, required=True, default=1, help='status')
    parser.add_argument('--task', type=str, default='classification')
    parser.add_argument('--main_dataset', type=str, required=True, help='UEA, UCR')
    parser.add_argument('--dataset', type=str, required=True, help='The dataset name, This can be set to ETTm1, ETTm2, traffic, weather')
    parser.add_argument('--method', type=str, required=True, default='MF-CLR', help='model name (only MF-CLR is included)')
    parser.add_argument('--use_gpu', type=bool, default=False, help='use_gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--batch_size', type=int, default=16, help='The batch size(defaults to 16)')
    parser.add_argument('--seed', type=int, default=42, help='seed')
    parser.add_argument('--lr', type=float, default=0.001, help='The learning rate(defaluts to 0.001)')
    parser.add_argument('--epochs', type=int, default=100, help='The number of epochs(defaults to 30)')
    parser.add_argument('--enc_len', type=int, default=128, help='input sequence length')
    parser.add_argument('--ot_granu', type=str, default='quarterly', help='frequency of the forecast target')
    parser.add_argument('--mask_rate', type=str, default='0.25', help='mask ratio')
    parser.add_argument('--save', type=bool, default=True, help='save the checkpoint')
    parser.add_argument('--window', type=int, default=7, help='window')
    parser.add_argument('--split', type=float, default=0.2, help='test ratio')
    parser.add_argument('--ph_dim', type=int, default=32, help='dimension of projector')
    parser.add_argument('--out_dim', type=int, default=64, help='dimension of output')
    parser.add_argument('--hidden_dim', type=int, default=128, help='dimension of hidden')
    parser.add_argument('--depth', type=int, default=4, help='depth')
    parser.add_argument('--encoding', type=str, default='whole', help='encoding style, options:[whole, cut, slide]')

    parser.add_argument('--clustering', type=int, default=1, help='Do clustering or not')
    parser.add_argument('--num_cluster', type=int, default=4, help='The number of cluster')
    parser.add_argument('--random_distance', type=int, default=0, help='For ablation, random distance or not')
    parser.add_argument('--random_distance_seed', type=int, default=0, help='The random seed of random_distance')
    parser.add_argument('--validation', type=int, default=0, help='validation or not')
    parser.add_argument('--save_repr', type=int, default=0, help='save test representations for visualization')
    parser.add_argument('--repr_save_dir', type=str, default=None, help='directory to save test representations')
    
    parser.add_argument('--cluster_method', type=str, default='kmeans')
    parser.add_argument('--weighting_method', type=str, default='original')
    parser.add_argument('--results_save_dir', type=str, default='results', help='root directory of the result CSVs')
    parser.add_argument('--tau_inst', type=float, default=0.0, help='SoftCLT soft instance temperature; 0 = off')
    parser.add_argument('--softclt_cache', type=str, default='softclt_cache')
    parser.add_argument('--softclt_precompute', type=int, default=0)
    parser.add_argument('--distance_metric', type=str, default='euclidean')

    args = parser.parse_args()
    
    # ##### fix random seeds for reproducibility ########
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    #####################################################

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    print('Args in experiment:')
    print(args)
    
    start_time = time.time()
    
    class_test = Public_Dataset_Classification(args)
    
    acc, precision, recall, F1, auc, prc = class_test.classify()
    
    train_time = time.time() - start_time
    
    print()
    print("="*50)
    print("Classification Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {F1:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"AUPRC: {prc:.4f}")
    print(f"Training Time: {train_time:.2f} seconds")
    print("="*50)
    
    eval_res = {
        'acc': acc,
        'auprc': prc,
        'auc': auc
    }
    
    if args.clustering:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
    else:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"

    if args.tau_inst > 0:
        project_name += f"_softclt_ti{args.tau_inst:g}"
    results_path = os.path.join(args.results_save_dir, args.task, args.main_dataset)
    
    results_df = classification_result_to_csv(
        method_name=project_name,
        main_dataset=args.main_dataset,
        path=results_path,
        eval_res=eval_res,
        random_distance=args.random_distance,
        random_distance_seed=args.random_distance_seed,
        validation=args.validation,
        train_time=train_time,
    )

