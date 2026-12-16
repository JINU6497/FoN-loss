import os
import random
import time
import torch
import warnings
import argparse
import numpy as np
import pandas as pd
from MFCLR import MF_CLR
from data.dataset_preprocessing_forecast import ETT_processing, traffic_processing, WTH_processing, exchange_processing
from sklearn.metrics import mean_squared_error
from clustering import get_k_means_cluster_pos_dist
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge


warnings.filterwarnings('ignore')
abs_path = os.path.dirname(os.path.realpath(__file__))


class Public_Dataset_MFCLR():  
    def __init__(self, args):
        assert args.dataset in ["traffic", "ETTh1", "ETTh2", "ETTm1", "ETTm2", "WTH", 'exchange_rate']
        assert args.ds in ["traffic", "ETTh1", "ETTh2", "ETTm1", "ETTm2", "WTH", 'exchange_rate']
        self.clustering = args.clustering
        self.task = args.task
        self.origin_file = args.dataset
        self.test_file = args.dataset + "_processed_OT=" + args.ot_granu
        self.data = args.ds
        self.fcst_granu = args.ot_granu
        self.enc_len = args.enc_len
        self.window_len = args.lookback
        self.pred_len = args.pred_len
        self.epoch = args.epochs
        self.device = self.resolve_device(args.device)  # accepts 0, '0', 'cuda:0', ...
        self.training = args.is_training
        self.saving = args.save
        self.learning_rate = args.lr
        self.projector_dim = args.ph_dim
        self.batch_size = args.batch_size
        if self.saving is True :
            os.makedirs("results/models/MFCLR/", exist_ok=True)

        self.output_dims = args.out_dim
        self.hidden_dims = args.hidden_dim
        self.depth = args.depth
        if args.ds == "traffic" :
            assert args.ot_granu in ["hourly", "daily"]
            if args.ot_granu == "hourly" :
                self.y_dim = 0
                self.pred_len_ori = 1 * self.pred_len
                self.grain_split_list = [401, 862]
            elif args.ot_granu == "daily" :
                self.y_dim = 400
                self.pred_len_ori = 24 * self.pred_len
                self.grain_split_list = [400, 862]
            self.total_dim = 862
        elif "ETTm" in args.ds:
            assert args.ot_granu in ["quarterly", "hourly", "daily", "weekly"]
            if args.ot_granu == "quarterly":
                self.y_dim = 0
                self.pred_len_ori = 1 * self.pred_len
                self.grain_split_list = [3, 5, 7]
            elif args.ot_granu == "hourly":
                self.y_dim = 2
                self.pred_len_ori = 4 * self.pred_len
                self.grain_split_list = [2, 5, 7]
            elif args.ot_granu == "daily":
                self.y_dim = 4
                self.pred_len_ori = 96 * self.pred_len
                self.grain_split_list = [2, 4, 7]
            elif args.ot_granu == "weekly":
                self.y_dim = 6
                self.pred_len_ori = 672 * self.pred_len  # 672 x 15 min = 1 week
                self.grain_split_list = [2, 3, 7]
            self.total_dim = 7

        elif "ETTh" in args.ds:
            assert args.ot_granu in ["quarterly", "hourly", "daily", "weekly"]
            if args.ot_granu == "quarterly":
                self.y_dim = 0
                self.pred_len_ori = 1 * self.pred_len
                self.grain_split_list = [3, 5, 7]
            elif args.ot_granu == "hourly":
                self.y_dim = 2
                self.pred_len_ori = 1 * self.pred_len  # hourly
                self.grain_split_list = [2, 5, 7]
            elif args.ot_granu == "daily":
                self.y_dim = 4
                self.pred_len_ori = 24 * self.pred_len  # 24 h = 1 day
                self.grain_split_list = [2, 4, 7]
            elif args.ot_granu == "weekly":
                self.y_dim = 6
                self.pred_len_ori = 168 * self.pred_len  # 168 h = 1 week
                self.grain_split_list = [2, 3, 7]
            self.total_dim = 7
        elif args.ds == "WTH":
            # Informer WTH: hourly, 12 variables
            assert args.ot_granu in ["hourly", "daily", "weekly"]
            
            # the target (DryBulbCelsius) is placed first
            self.y_dim = 0
            
            if args.ot_granu == "hourly":
                self.pred_len_ori = 1 * self.pred_len
                self.grain_split_list = [1, 4, 7, 12]
            elif args.ot_granu == "daily":
                self.pred_len_ori = 24 * self.pred_len
                self.grain_split_list = [1, 4, 7, 12]
            elif args.ot_granu == "weekly":
                self.pred_len_ori = 168 * self.pred_len
                self.grain_split_list = [1, 4, 7, 12]
            
            self.total_dim = 12
        elif args.ds == "exchange_rate" :
            assert args.ot_granu in ["daily", "weekly", "monthly"]
            if args.ot_granu == "daily" :
                self.y_dim = 0
                self.pred_len_ori = 1 * self.pred_len
                self.grain_split_list = [3, 5, 8]
            elif args.ot_granu == "weekly" :
                self.y_dim = 2
                self.pred_len_ori = 7 * self.pred_len
                self.grain_split_list = [2, 5, 8]
            elif args.ot_granu == "monthly" :
                self.y_dim = 4
                self.pred_len_ori = 30 * self.pred_len
                self.grain_split_list = [2, 4, 8]
            self.total_dim = 8

    def resolve_device(self, dev):
        # an integer or a digit string means cuda:<id>
        if isinstance(dev, int):
            dev = f"cuda:{dev}"
        if isinstance(dev, str) and dev.isdigit():
            dev = f"cuda:{dev}"
        if isinstance(dev, str) and dev.startswith("cuda"):
            if not torch.cuda.is_available():
                print("[WARN] CUDA not available. Falling back to CPU.")
                dev = "cpu"
        if dev == "mps" and not torch.backends.mps.is_available():
            print("[WARN] MPS not available. Falling back to CPU.")
            dev = "cpu"
        return torch.device(dev)
    
    def read_file(self):
        return pd.read_csv("../datasets/" + self.origin_file + ".csv")
    

    def gen_enc_array(self, keep_date= False):
        df = self.read_file()
        if "ETT" in self.data:
            df = ETT_processing(self.origin_file, self.fcst_granu, df)
        elif self.data == "traffic" :
            df = traffic_processing(self.origin_file, self.fcst_granu, df)
        elif self.data == "WTH" :
            df = WTH_processing(self.origin_file, self.fcst_granu, df)
        elif self.data == "exchange_rate" :
            df = exchange_processing(self.origin_file, self.fcst_granu, df)
        else : raise
        if keep_date is False :
            df.drop(columns= ["date"], inplace= True)  
        
        if self.data == "traffic" :
            data_array = df.values[ : ,  : -1]
            OT_array = df.values[ : , -1]
            if self.fcst_granu == "hourly" :
                data_array = np.insert(data_array, 0, OT_array, axis= 1)
            elif self.fcst_granu == "daily" :
                data_array = np.insert(data_array, 400, OT_array, axis= 1)

        elif "ETTm" in self.data:
            data_array = df.values[ : ,  : -1]
            OT_array = df.values[ : , -1]
            if self.fcst_granu == "quarterly" :
                data_array = np.insert(data_array, 0, OT_array, axis= 1)
            elif self.fcst_granu == "hourly" :
                data_array = np.insert(data_array, 2, OT_array, axis= 1)
            elif self.fcst_granu == "daily" :
                data_array = np.insert(data_array, 4, OT_array, axis= 1)
                
        elif "ETTh" in self.data:
            data_array = df.values[:, :-1]
            OT_array = df.values[:, -1]
            if self.fcst_granu == "quarterly":
                data_array = np.insert(data_array, 0, OT_array, axis=1)
            elif self.fcst_granu == "hourly":
                data_array = np.insert(data_array, 2, OT_array, axis=1)
            elif self.fcst_granu == "daily":
                data_array = np.insert(data_array, 4, OT_array, axis=1)
            elif self.fcst_granu == "weekly":
                data_array = np.insert(data_array, 6, OT_array, axis=1)
                
        elif self.data == "WTH":
            # Informer WTH dataset (hourly), original columns without preprocessing
            feature_cols = [
                "Visibility", 
                "DryBulbFarenheit", 
                "DryBulbCelsius",
                "WetBulbFarenheit",
                "WetBulbCelsius",
                "DewPointFarenheit", 
                "DewPointCelsius",
                "RelativeHumidity", 
                "WindSpeed", 
                "WindDirection",
                "StationPressure", 
                "Altimeter"
            ]
            
            # the target column (DryBulbCelsius) is placed first
            target_col = "DryBulbCelsius"
            if target_col in feature_cols:
                feature_cols.remove(target_col)
            re_cols = [target_col] + feature_cols
            
            df = df.reindex(columns=re_cols)
            data_array = df.values
            
        elif self.data == "exchange_rate" :
            # 8 currencies: AUD, GBP, CAD, CHF, CNY, JPY, NZD, SGD
            data_array = df.values[ : ,  : -1]
            OT_array = df.values[ : , -1]
            if self.fcst_granu == "daily" :
                data_array = np.insert(data_array, 0, OT_array, axis= 1)
            elif self.fcst_granu == "weekly" :
                data_array = np.insert(data_array, 2, OT_array, axis= 1)
            elif self.fcst_granu == "monthly" :
                data_array = np.insert(data_array, 4, OT_array, axis= 1)
    
        return data_array
    

    def data_split(self, data_array_norm, _method= "cut"):
        assert _method in ["slide", "cut"]
        if _method == "cut" :
            cut_rows = int(np.floor(data_array_norm.shape[0] / self.enc_len)) * self.enc_len
            data_array_norm = data_array_norm[-cut_rows : , : ]
            win_num = data_array_norm.shape[0] // self.enc_len
            reconstruct_data = []
            for i in range(win_num):
                start = data_array_norm.shape[0]  - (win_num - i) * self.enc_len
                end = start + self.enc_len
                reconstruct_data.append(data_array_norm[start : end, : ])
            return np.array(reconstruct_data)
        elif _method == "slide" :
            win_num = data_array_norm.shape[0] - self.enc_len + 1
            reconstruct_data = []
            for i in range(win_num):
                start = i
                end = start + self.enc_len
                reconstruct_data.append(data_array_norm[start : end, : ])
            return np.array(reconstruct_data)
    

    def normalisation(self, inputArray, meanlist= None, stdlist= None):
        if meanlist is None and stdlist is None :
            meanlist, stdlist = [], []
            normalised_array = []
            for j in range(inputArray.shape[1]):
                normalised_array.append((inputArray[:, j] - np.mean(inputArray[:, j])) / np.std(inputArray[:, j]))
                meanlist.append(np.mean(inputArray[:, j]))
                stdlist.append(np.std(inputArray[:, j]))
            return np.array(normalised_array).T, meanlist, stdlist
        else :
            normalised_array = []
            for j in range(inputArray.shape[1]):
                normalised_array.append((inputArray[:, j] - meanlist[j]) / stdlist[j])
            return np.array(normalised_array).T, meanlist, stdlist

    def encoding(self, data_array_encode, test_array, loss_weight_matrix):
        print("fitting input size : ", data_array_encode.shape)
        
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
            task = "forecasting",
            clustering = args.clustering,
        )
        if self.training is True :
            loss_log = model.fit(
                train_data= data_array_encode,
                n_epochs= self.epoch,
                verbose= True,
                weight_matrix =loss_weight_matrix
            )
            if self.saving is True :
                os.makedirs("results/models/MFCLR/", exist_ok=True)
                model.save("results/models/MFCLR/" + self.test_file + ".pkl")
        else :
            try :
                model.load("results/models/MFCLR/" + self.test_file + ".pkl")
            except :
                loss_log = model.fit(
                    train_data= data_array_encode,
                    n_epochs= self.epoch,
                    verbose= True,
                    weight_matrix= loss_weight_matrix
                )

        print("encoding input size : ", data_array_encode.shape)
        padding = 0
        train_repr = model.encode(
            data_array_encode, 
            casual= False, 
            sliding_length= None, 
            sliding_padding= padding,
        )
        print("origin train_repr.shape : ", train_repr.shape)
        train_repr = train_repr.reshape(-1, train_repr.shape[-1])
        print("train_repr.shape : ", train_repr.shape)
        test_repr = model.encode(
            test_array.reshape(1, test_array.shape[0], test_array.shape[1]), 
            casual= False, 
            sliding_length= None, 
            sliding_padding= padding,
        )
        test_repr = test_repr.reshape(-1, test_repr.shape[-1])
        print("test_repr.shape : ", test_repr.shape)
        all_repr = np.concatenate([train_repr, test_repr], axis= 0)
        print("all_repr.shape : ", all_repr.shape)
        print()
        return all_repr
    

    def dataset_construct(self, inputArray, all_repr, OT_app= True, _shuffle= True):
        
        if self.data == "traffic" :
            if self.fcst_granu == "hourly" :
                pass
            elif self.fcst_granu == "daily" :
                inputArray = inputArray[ : int(inputArray.shape[0] / 24) * 24]
                all_repr = all_repr[ : int(all_repr.shape[0] / 24) * 24]

        elif "ETTm" in self.data:
            if self.fcst_granu == "quarterly" :
                pass
            elif self.fcst_granu == "hourly" :
                inputArray = inputArray[ : int(inputArray.shape[0] / 4) * 4]
                all_repr = all_repr[ : int(all_repr.shape[0] / 4) * 4]
            elif self.fcst_granu == "daily" :
                inputArray = inputArray[ : int(inputArray.shape[0] / 96) * 96]
                all_repr = all_repr[ : int(all_repr.shape[0] / 96) * 96]
        elif "ETTh" in self.data:
            if self.fcst_granu == "quarterly":
                pass
            elif self.fcst_granu == "hourly":
                pass  # ETTh is already hourly
            elif self.fcst_granu == "daily":
                inputArray = inputArray[:int(inputArray.shape[0] / 24) * 24]
                all_repr = all_repr[:int(all_repr.shape[0] / 24) * 24]
            elif self.fcst_granu == "weekly":
                inputArray = inputArray[:int(inputArray.shape[0] / 168) * 168]
                all_repr = all_repr[:int(all_repr.shape[0] / 168) * 168]
        elif self.data == "WTH":
            # Informer WTH: hourly
            if self.fcst_granu == "hourly":
                pass
            elif self.fcst_granu == "daily":
                inputArray = inputArray[:int(inputArray.shape[0] / 24) * 24]
                all_repr = all_repr[:int(all_repr.shape[0] / 24) * 24]
            elif self.fcst_granu == "weekly":
                inputArray = inputArray[:int(inputArray.shape[0] / 168) * 168]
                all_repr = all_repr[:int(all_repr.shape[0] / 168) * 168]
        
        elif self.data == "exchange_rate" :
            if self.fcst_granu == "daily" :
                pass
            elif self.fcst_granu == "weekly" :
                inputArray = inputArray[ : int(inputArray.shape[0] / 7) * 7]
                all_repr = all_repr[ : int(all_repr.shape[0] / 7) * 7]
            elif self.fcst_granu == "monthly" :
                inputArray = inputArray[ : int(inputArray.shape[0] / 30) * 30]
                all_repr = all_repr[ : int(all_repr.shape[0] / 30) * 30]
                
        min_length = min(inputArray.shape[0], all_repr.shape[0])
        inputArray = inputArray[-min_length : ]
        all_repr = all_repr[-min_length : ]
        print("truncated size : ", inputArray.shape, all_repr.shape)
        _T = inputArray.shape[0]

        win_num = (_T - self.pred_len_ori) // self.window_len
        print(win_num, _T, self.pred_len_ori, self.window_len)
        train_x, train_y, test_x, test_y = [], [], [], []
        for i in range(win_num) :
            x_start = (_T - self.pred_len_ori) - (win_num - i) * self.window_len
            x_end = x_start + self.window_len
            y_start = x_end
            y_end = y_start + self.pred_len_ori
            if i != win_num - 1 :
                if OT_app is True :
                    this_x = all_repr[x_start : x_end, : ]
                    this_OT = inputArray[x_start : x_end, self.y_dim].reshape(-1, 1)
                    this_x = np.concatenate((this_x, this_OT), axis= 1)
                    train_x.append(this_x)
                else :
                    train_x.append(all_repr[x_start : x_end, : ])
                train_y.append([inputArray[k, self.y_dim] for k in range(y_start, y_end, self.pred_len_ori // self.pred_len)])
            else :
                if OT_app is True :
                    this_x = all_repr[x_start : x_end, : ]
                    this_OT = inputArray[x_start : x_end, self.y_dim].reshape(-1, 1)
                    this_x = np.concatenate((this_x, this_OT), axis= 1)
                    test_x.append(this_x)
                else :
                    test_x.append(all_repr[x_start : x_end, : ])
                print(y_start, self.pred_len_ori, y_end, self.pred_len, inputArray.shape)
                test_y.append([inputArray[k, self.y_dim] for k in range(y_start, y_end, self.pred_len_ori // self.pred_len)])
        
        train_x = np.array(train_x)
        train_y = np.array(train_y)
        test_x = np.array(test_x)
        test_y = np.array(test_y)
        print("window number : ", win_num)
        print("original input size : ", inputArray.shape)
        print("train_x shape : ", train_x.shape)
        print("train_y shape : ", train_y.shape)
        print("test_x shape : ", test_x.shape)
        print("test_y shape : ", test_y.shape)

        if _shuffle is True :
            random_idx = np.random.permutation(train_x.shape[0])
            train_x = train_x[random_idx]
            train_y = train_y[random_idx]
        
        return train_x, train_y, test_x, test_y


    def fit_ridge(self, train_features, train_y, valid_features, valid_y, MAX_SAMPLES=100000):
        # If the training set is too large, subsample MAX_SAMPLES examples
        if train_features.shape[0] > MAX_SAMPLES:
            split = train_test_split(
                train_features, train_y,
                train_size= MAX_SAMPLES, random_state= 0
            )
            train_features = split[0]
            train_y = split[2]
        if valid_features.shape[0] > MAX_SAMPLES:
            split = train_test_split(
                valid_features, valid_y,
                train_size= MAX_SAMPLES, random_state= 0
            )
            valid_features = split[0]
            valid_y = split[2]
        
        alphas = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
        valid_results = []
        for alpha in alphas:
            lr = Ridge(alpha= alpha).fit(train_features, train_y)
            valid_pred = lr.predict(valid_features)
            score = np.sqrt(((valid_pred - valid_y) ** 2).mean()) + np.abs(valid_pred - valid_y).mean()
            valid_results.append(score)
        best_alpha = alphas[np.argmin(valid_results)]
        
        lr = Ridge(alpha=best_alpha)
        lr.fit(train_features, train_y)
        return lr


    def cal_loss(self, preds, labels):
        assert np.ndim(preds) == np.ndim(labels) == 1
        assert preds.shape[0] == labels.shape[0]
        mse = mean_squared_error(labels, preds)
        mae = abs(preds - labels).mean()
        mape = (abs(preds - labels) / labels).mean()
        return mse, mae, mape

    
    def fcst(self, clustering=False, n_cluster=3, cluster_method='kmeans', 
            weighting_method=None, distance_metric='euclidean',):
        # encoding
        data_array = self.gen_enc_array()
        
        # Now split into train and test
        data_array_train = data_array[ : -self.pred_len_ori, : ]
        data_array_test = data_array[-self.pred_len_ori : , : ]

        # Apply clustering on ENTIRE dataset (before train/test split)
        cluster_labels = None
        loss_weight_matrix = None
        og_cluster_labels = None

        # Normalization (fit on train, transform both)
        data_array_train_norm, mean, std = self.normalisation(data_array_train)
        data_array_test_norm, _, _ = self.normalisation(data_array_test, mean, std)
        print("data_array_train shape : ", data_array_train.shape)
        print("data_array_train_norm shape : ", data_array_train_norm.shape)
              
        if clustering:
            # Perform clustering on entire data
            cluster_labels, loss_weight_matrix, scaled_data = get_k_means_cluster_pos_dist(
                data_array_train_norm, distance_metric, n_cluster, cluster_method,weighting_method
            )
            og_cluster_labels = cluster_labels.copy()
            
            # Add cluster labels as an additional feature to entire dataset
            cluster_feature = cluster_labels.reshape(-1, 1)
            data_array_train_norm = np.concatenate([data_array_train_norm, cluster_feature], axis=1)
        
            data_array_train_norm_enc = data_array_train_norm[:, :-1]
            data_array_test_norm_enc = data_array_test_norm
            cluster_norm_train = data_array_train_norm[:, -1:]
            cluster_norm_test = data_array_test_norm[:, -1:]
        else:
            data_array_train_norm_enc = data_array_train_norm
            data_array_test_norm_enc = data_array_test_norm
            
        # Encoding (without cluster labels)
        data_array_enc = self.data_split(data_array_train_norm)
        all_repr = self.encoding(data_array_enc, data_array_test_norm_enc, loss_weight_matrix)
        
        # MFCLR_FCST_APPEND_CLUSTER=0 keeps the ridge-regression input identical to the
        # baseline (no extra column). With the default (1) an extra column is appended to the representations:
        # cluster labels for the training rows, but the last data column (the target variable) for the test rows.
        if clustering and os.environ.get('MFCLR_FCST_APPEND_CLUSTER', '1') != '0':
            # match the number of rows of all_repr
            repr_size = all_repr.shape[0]
            
            # cut the cluster-label column to the same length
            if repr_size <= cluster_norm_train.shape[0]:
                # training rows only
                cluster_norm_adjusted = cluster_norm_train[:repr_size]
            else:
                # training and test rows
                cluster_norm_full = np.concatenate([cluster_norm_train, cluster_norm_test], axis=0)
                cluster_norm_adjusted = cluster_norm_full[:repr_size]
            
            # Reshape to match all_repr dimensions
            if len(all_repr.shape) == 2:
                all_repr = np.concatenate([all_repr, cluster_norm_adjusted], axis=1)
        
        # Concatenate normalized data for dataset construction
        data_array_norm = np.concatenate([data_array_train_norm_enc, data_array_test_norm_enc], axis=0)
        train_x, train_y, test_x, test_y = self.dataset_construct(data_array_norm, all_repr)
        print()
        
        # Train-validation split
        x_train, x_valid = train_x[ : int(train_x.shape[0] * 0.8), : ], train_x[int(train_x.shape[0] * 0.8) : , : ]
        y_train, y_valid = train_y[ : int(train_y.shape[0] * 0.8), : ], train_y[int(train_y.shape[0] * 0.8) : , : ]
        x_train = x_train.reshape(x_train.shape[0], -1)
        x_valid = x_valid.reshape(x_valid.shape[0], -1)
        print("x_train.shape : ", x_train.shape)
        print("y_train.shape : ", y_train.shape)
        print("x_valid.shape : ", x_valid.shape)
        print("y_valid.shape : ", y_valid.shape)
        
        predict_model = self.fit_ridge(x_train, y_train, x_valid, y_valid)
        
        # Forecast
        t = time.time()
        test_x = test_x.reshape(test_x.shape[0], -1)
        test_pred = predict_model.predict(test_x)
        fit_time = time.time() - t
        print(test_pred)
        print(test_y)
        print(test_pred.shape, test_y.shape)
        print("fit time : ", fit_time)
        mse, mae, mape = self.cal_loss(test_pred.reshape(-1, ), test_y.reshape(-1, ))
        print("normalised : ", mse, mae, mape)
        print("mean : ", mean[self.y_dim], "std : ", std[self.y_dim])
        
        if clustering:
            # Return additional clustering information if needed
            return mse, mae, loss_weight_matrix, og_cluster_labels
        else:
            return mse, mae




def forecast_result_to_csv(method_name, dataset, path, eval_res, 
                          random_distance, random_distance_seed, validation, 
                          train_time):
    """
    Save forecasting results to CSV file
    """

    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    result_path = os.path.join(path, f"{dataset}_results.csv")
    
    
    # Prepare value dictionary
    value_dict = {}
    value_dict['Method'] = method_name
    
    # Extract values from eval_res
    for pred_len in eval_res['ours']:
        value_dict[f'MSE_{pred_len}_norm'] = eval_res['ours'][pred_len]['norm']['MSE']
        value_dict[f'MAE_{pred_len}_norm'] = eval_res['ours'][pred_len]['norm']['MAE']
    
    # Add training time
    value_dict['train_time'] = str(train_time)
    
    # Create DataFrame with single row
    results = pd.DataFrame([value_dict])
    
    # Reorder columns to ensure train_time is last
    cols = [col for col in results.columns if col != 'train_time']
    cols.append('train_time')
    results = results[cols]
    
    # Save or append to existing file
    if os.path.exists(result_path):
        past = pd.read_csv(result_path, index_col=0)
        
        # Ensure consistent column order when concatenating
        # Add missing columns to past DataFrame if any
        for col in results.columns:
            if col not in past.columns:
                past[col] = None
        
        # Reorder past DataFrame columns to match
        past = past[cols]
        
        total = pd.concat([past, results], axis=0, ignore_index=True)
        total.to_csv(result_path)
        print(f"Results appended to: {result_path}")
    else:
        results.to_csv(result_path)
        print(f"Results saved to: {result_path}")
    
    print("\nSaved values:")
    for key, value in value_dict.items():
        if key != 'Method' and key != 'train_time':
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
    
    return results

if __name__ == "__main__" :
    parser = argparse.ArgumentParser()
    parser.add_argument('--is_training', type=bool, required=True, default=1, help='status')
    parser.add_argument('--task', type=str, default='forecast')
    parser.add_argument('--dataset', type=str, required=True, help='The dataset name, This can be set to ETTm1, ETTm2, traffic, WTH')
    parser.add_argument('--device', type=str, default='0', help='device ids of multile gpus')
    parser.add_argument('--seed', type=int, default=42, help='seed')
    parser.add_argument('--method', type=str, required=True, default='MF-CLR', help='model name (only MF-CLR is included)')
    parser.add_argument('--use_gpu', type=bool, default=False, help='use_gpu')
    parser.add_argument('--batch_size', type=int, default=16, help='The batch size(defaults to 16)')
    parser.add_argument('--lr', type=float, default=0.001, help='The learning rate(defaluts to 0.001) for ')
    parser.add_argument('--epochs', type=int, default=100, help='The number of epochs(defaults to 30)')
    parser.add_argument('--enc_len', type=int, default=30, help='input sequence length')
    parser.add_argument('--ot_granu', type=str, default='quarterly', help='frequency of the forecast target')
    parser.add_argument('--save', type=bool, default=True, help='save the checkpoint')
    parser.add_argument('--ph_dim', type=int, default=32, help='dimension of projector')
    parser.add_argument('--out_dim', type=int, default=64, help='dimension of output')
    parser.add_argument('--hidden_dim', type=int, default=128, help='dimension of hidden')
    parser.add_argument('--depth', type=int, default=4, help='numbers of dilated convolutional layers')

    parser.add_argument('--clustering', type=int, default=1, help='Do clustering or not')
    parser.add_argument('--num_cluster', type=int, default=4, help='The number of cluster')
    parser.add_argument('--random_distance', type=int, default=0, help='For ablation, random distance or not')
    parser.add_argument('--random_distance_seed', type=int, default=0, help='The random seed of random_distance')
    parser.add_argument('--validation', type=int, default=0, help='validation or not')
    
    parser.add_argument('--cluster_method', type=str, default='kmeans')
    parser.add_argument('--weighting_method', type=str, default='original')
    parser.add_argument('--results_save_dir', type=str, default='results', help='root directory of the result CSVs')
    parser.add_argument('--distance_metric', type=str, default='euclidean')

    args = parser.parse_args()
    if args.method != 'MF-CLR':
        raise ValueError('only --method MF-CLR is included in this repository')
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    
    print('Args in experiment:')
    print(args)

    if args.clustering:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
    else:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}"
    
    # ##### fix random seeds for reproducibility ########
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    #####################################################
    
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    
    data_parser = {
        'ETTh1': {
            'hourly': {'predlen': [24, 168], 'lookback': [96, 336]},
            'daily': {'predlen': [168, 336], 'lookback': [336, 720]},
            'weekly': {'predlen': [336, 720], 'lookback': [720, 1440]}
        },
        'ETTh2': {
            'hourly': {'predlen': [24, 168], 'lookback': [96, 336]},
            'daily': {'predlen': [168, 336], 'lookback': [336, 720]},
            'weekly': {'predlen': [336, 720], 'lookback': [720, 1440]}
        },
        'ETTm1': {
            'quarterly': {'predlen': [48, 672], 'lookback': [128, 1024]},
            'hourly': {'predlen': [24, 336], 'lookback': [64, 512]},
            'daily': {'predlen': [7, 30], 'lookback': [16, 64]}
        },
        'ETTm2': {
            'quarterly': {'predlen': [48, 672], 'lookback': [128, 1024]},
            'hourly': {'predlen': [24, 336], 'lookback': [64, 512]},
            'daily': {'predlen': [7, 30], 'lookback': [16, 64]}
        },
        'traffic': {
            'hourly': {'predlen': [168, 336], 'lookback': [256, 512]},
            'daily': {'predlen': [7, 14], 'lookback': [16, 32]}
        },
        'WTH': {
            'hourly': {'predlen': [24, 168], 'lookback': [96, 336]},      # 1 day, 1 week
            'daily': {'predlen': [7, 30], 'lookback': [14, 60]},          # 1 week, 1 month
            'weekly': {'predlen': [4, 13], 'lookback': [8, 26]}           # 1 month, 1 quarter
        },
        'exchange_rate': {
            'daily': {'predlen': [7, 30], 'lookback': [32, 128]},
            'weekly': {'predlen': [4, 12], 'lookback': [12, 52]},
            'monthly': {'predlen': [3, 12], 'lookback': [6, 24]}
        }
    }
    
    args.ds = args.dataset
    
    predlen = data_parser[args.dataset][args.ot_granu]['predlen']
    lookback = data_parser[args.dataset][args.ot_granu]['lookback']
    
    eval_res = {'ours': {}}
    
    # Run experiments for each prediction length
    for jj in range(len(predlen)):
        args.pred_len = predlen[jj]
        args.lookback = lookback[jj]
        
        print(f"\n{'-'*60}")
        print(f"Experiment {jj+1}/{len(predlen)}: pred_len={predlen[jj]}, lookback={lookback[jj]}")
        print(f"{'-'*60}")
        
        # Start time measurement for this prediction length
        start_time = time.time()
        
        # Initialize model
        CLR_EXP = Public_Dataset_MFCLR(args)
        
        # Run forecasting
        results = CLR_EXP.fcst(
            args.clustering, 
            args.num_cluster, 
            args.cluster_method, 
            args.weighting_method, 
            args.distance_metric
        )
        
        train_time = time.time() - start_time
        
        # Parse results based on clustering
        if args.clustering:
            mse_norm, mae_norm, loss_weight_matrix, og_cluster_labels = results
        else:
            mse_norm, mae_norm = results
        
        # Store results for this prediction length
        eval_res['ours'][predlen[jj]] = {
            'norm': {
                'MSE': mse_norm,
                'MAE': mae_norm
            }
        }
        
    if args.clustering:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_{args.num_cluster}_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.ot_granu}"
    else:
        project_name = f"{args.task}_{args.seed}_{args.dataset}_0_{args.cluster_method}_{args.weighting_method}_{args.distance_metric}_{args.ot_granu}"
    
    results_path = os.path.join(args.results_save_dir, args.task)
    
    forecast_result_to_csv(
        method_name=project_name,
        dataset=args.dataset,
        path=results_path,
        eval_res=eval_res,
        random_distance=args.random_distance,
        random_distance_seed=args.random_distance_seed,
        validation=args.validation,
        train_time=train_time,
    )
    
    print("Results saved successfully!")