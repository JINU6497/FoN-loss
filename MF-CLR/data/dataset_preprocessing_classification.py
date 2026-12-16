import os
import numpy as np
from scipy.io.arff import loadarff
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split


abs_path = os.path.dirname(os.path.realpath(__file__))

# resampling config of each dataset: [(start_dim, end_dim, sampling_freq), ...]
# sample_config = [[sample_start, sample_end, sample_freq]]
UEA_config = {
    "ArticularyWordRecognition" : [(3, 6, 2), (6, 9, 3)],
    "AtrialFibrillation" : [(1, 2, 2)],
    "BasicMotions" : [(3, 6, 2)],
    "CharacterTrajectories" : [(2, 3, 2)],
    "Cricket" : [(3, 6, 3)],
    "DuckDuckGeese" : [(500, 1000, 2), (1000, 1345, 3)],
    "EigenWorms" : [(3, 6, 4)],
    "Epilepsy" : [(2, 3, 2)],
    "ERing" : [(2, 4, 5)],
    "EthanolConcentration" : [(2, 3, 17)],
    "FaceDetection" : [(72, 144, 2)],
    "FingerMovements" : [(19, 28, 2)],
    "HandMovementDirection" : [(5, 8, 2),(8, 10, 4)],
    "Handwriting" : [(2, 3, 2)],
    "Heartbeat" : [(21, 41, 3), (41, 61, 5)],
    "InsectWingbeat" : [(100, 200, 2)],
    "JapaneseVowels" : [(6, 12, 2)],
    "Libras" : [(1, 2, 3)],
    "LSST" : [(2, 4, 2), (4, 6, 3)],
    "MotorImagery" : [(16, 32, 2), (32, 48, 3), (48, 64, 10)],
    "NATOPS" : [(12, 24, 3)],
    "PEMS-SF" : [(321, 642, 2), (642, 963, 3)],
    "PenDigits" : [(1, 2, 2)],
    "PhonemeSpectra" : [(6, 11, 7)],
    "RacketSports" : [(3, 6, 2)],
    "SelfRegulationSCP1" : [(2, 6, 4)],
    "SelfRegulationSCP2" : [(2, 7, 4)],
    "SpokenArabicDigits" : [(6, 13, 3)],
    "StandWalkJump" : [(2, 4, 5)],
    "UWaveGestureLibrary" : [(1, 2, 3), (2, 3, 5)],
}

UCR_config = {
    # A
    "ACSF1": [(0, 1, 4)],  # length 1460 (strong downsampling)
    "Adiac": [(0, 1, 3)],  # length 176
    "AllGestureWiimoteX": [(0, 1, 3)],  # length 400
    "AllGestureWiimoteY": [(0, 1, 3)],
    "AllGestureWiimoteZ": [(0, 1, 3)],
    "ArrowHead": [(0, 1, 3)],  # length 251
    
    # B
    "Beef": [(0, 1, 4)],  # length 470
    "BeetleFly": [(0, 1, 4)],  # length 512
    "BirdChicken": [(0, 1, 4)],  # length 512
    "BME": [(0, 1, 2)],  # length 128 (medium)
    
    # C
    "Car": [(0, 1, 4)],  # length 577
    "CBF": [(0, 1, 2)],  # length 128
    "ChlorineConcentration": [(0, 1, 3)],  # length 166
    "Chinatown": [(0, 1, 2)],  # length 24 (very short)
    "CinCECGTorso": [(0, 1, 4)],  # length 1639 (very long)
    "Coffee": [(0, 1, 3)],  # length 286
    "Computers": [(0, 1, 3)],  # length 720
    "CricketX": [(0, 1, 3)],  # length 300
    "CricketY": [(0, 1, 3)],
    "CricketZ": [(0, 1, 3)],
    "Crop": [(0, 1, 2)],  # length 46 (short)
    
    # D
    "DiatomSizeReduction": [(0, 1, 3)],  # length 345
    "DistalPhalanxOutlineAgeGroup": [(0, 1, 2)],  # length 80
    "DistalPhalanxOutlineCorrect": [(0, 1, 2)],
    "DistalPhalanxTW": [(0, 1, 2)],
    "DodgerLoopDay": [(0, 1, 3)],  # length 288
    "DodgerLoopGame": [(0, 1, 3)],
    "DodgerLoopWeekend": [(0, 1, 3)],
    
    # E
    "Earthquakes": [(0, 1, 4)],  # length 512
    "ECG200": [(0, 1, 2)],  # length 96
    "ECG5000": [(0, 1, 3)],  # length 140
    "ECGFiveDays": [(0, 1, 2)],  # length 136
    "ElectricDevices": [(0, 1, 2)],  # length 96
    "EOGHorizontalSignal": [(0, 1, 4)],  # length 1250 (long)
    "EOGVerticalSignal": [(0, 1, 4)],  # length 1250
    "EthanolLevel": [(0, 1, 4)],  # length 1751 (very long)
    
    # F
    "FaceFour": [(0, 1, 4)],  # length 350
    "FaceAll": [(0, 1, 2)],  # length 131
    "FacesUCR": [(0, 1, 2)],  # length 131
    "FiftyWords": [(0, 1, 3)],  # length 270
    "Fish": [(0, 1, 3)],  # length 463
    "FordA": [(0, 1, 4)],  # length 500
    "FordB": [(0, 1, 4)],  # length 500
    "FreezerRegularTrain": [(0, 1, 3)],  # length 301
    "FreezerSmallTrain": [(0, 1, 3)],  # length 301
    "Fungi": [(0, 1, 3)],  # length 201
    
    # G
    "GestureMidAirD1": [(0, 1, 3)],  # length 360
    "GestureMidAirD2": [(0, 1, 3)],
    "GestureMidAirD3": [(0, 1, 3)],
    "GesturePebbleZ1": [(0, 1, 4)],  # length 460
    "GesturePebbleZ2": [(0, 1, 4)],
    "GunPoint": [(0, 1, 2)],  # length 150
    "GunPointAgeSpan": [(0, 1, 2)],
    "GunPointMaleVersusFemale": [(0, 1, 2)],
    "GunPointOldVersusYoung": [(0, 1, 2)],
    
    # H
    "Ham": [(0, 1, 3)],  # length 431
    "HandOutlines": [(0, 1, 8)],  # length 2500 (very long)
    "Haptics": [(0, 1, 4)],  # length 1092
    "Herring": [(0, 1, 4)],  # length 512
    "HouseTwenty": [(0, 1, 8)],  # length 2000 (very long)
    
    # I
    "InlineSkate": [(0, 1, 8)],  # length 1882 (very long)
    "InsectEPGRegularTrain": [(0, 1, 4)],  # length 601
    "InsectEPGSmallTrain": [(0, 1, 4)],
    "InsectWingbeatSound": [(0, 1, 3)],  # length 256
    "ItalyPowerDemand": [(0, 1, 2)],  # length 24 (very short)
    
    # L
    "LargeKitchenAppliances": [(0, 1, 4)],  # length 720
    "Lightning2": [(0, 1, 4)],  # length 637
    "Lightning7": [(0, 1, 3)],  # length 319
    
    # M
    "Mallat": [(0, 1, 4)],  # length 1024
    "Meat": [(0, 1, 3)],  # length 448
    "MedicalImages": [(0, 1, 2)],  # length 99
    "MelbournePedestrian": [(0, 1, 2)],  # length 24 (very short)
    "MiddlePhalanxOutlineAgeGroup": [(0, 1, 2)],  # length 80
    "MiddlePhalanxOutlineCorrect": [(0, 1, 2)],
    "MiddlePhalanxTW": [(0, 1, 2)],
    "MixedShapesRegularTrain": [(0, 1, 4)],  # length 1024
    "MixedShapesSmallTrain": [(0, 1, 4)],
    "MoteStrain": [(0, 1, 2)],  # length 84
    
    # N
    "NonInvasiveFetalECGThorax1": [(0, 1, 4)],  # length 1500
    "NonInvasiveFetalECGThorax2": [(0, 1, 4)],
    
    # O
    "OliveOil": [(0, 1, 4)],  # length 570
    "OSULeaf": [(0, 1, 4)],  # length 427
    
    # P
    "PhalangesOutlinesCorrect": [(0, 1, 2)],  # length 80
    "Phoneme": [(0, 1, 4)],  # length 1024
    "PickupGestureWiimoteZ": [(0, 1, 3)],  # length 361
    "PigAirwayPressure": [(0, 1, 8)],  # length 2000 (very long)
    "PigArtPressure": [(0, 1, 8)],
    "PigCVP": [(0, 1, 8)],
    "PLAID": [(0, 1, 4)],  # length 1345
    "Plane": [(0, 1, 2)],  # length 144
    "PowerCons": [(0, 1, 2)],  # length 144
    "ProximalPhalanxOutlineAgeGroup": [(0, 1, 2)],  # length 80
    "ProximalPhalanxOutlineCorrect": [(0, 1, 2)],
    "ProximalPhalanxTW": [(0, 1, 2)],
    
    # R
    "RefrigerationDevices": [(0, 1, 4)],  # length 720
    "Rock": [(0, 1, 8)],  # length 2844 (very long)
    
    # S
    "ScreenType": [(0, 1, 4)],  # length 720
    "SemgHandGenderCh2": [(0, 1, 4)],  # length 1500
    "SemgHandMovementCh2": [(0, 1, 4)],
    "SemgHandSubjectCh2": [(0, 1, 4)],
    "ShakeGestureWiimoteZ": [(0, 1, 3)],  # length 385
    "ShapeletSim": [(0, 1, 4)],  # length 500
    "ShapesAll": [(0, 1, 4)],  # length 512
    "SmallKitchenAppliances": [(0, 1, 4)],  # length 720
    "SmoothSubspace": [(0, 1, 2)],  # length 15 (very short)
    "SonyAIBORobotSurface1": [(0, 1, 3)],  # length 280
    "SonyAIBORobotSurface2": [(0, 1, 3)],  # length 260
    "StarLightCurves": [(0, 1, 4)],  # length 1024
    "Strawberry": [(0, 1, 3)],  # length 235
    "SwedishLeaf": [(0, 1, 2)],  # length 128
    "Symbols": [(0, 1, 3)],  # length 398
    "SyntheticControl": [(0, 1, 2)],  # length 60
    
    # T
    "ToeSegmentation1": [(0, 1, 3)],  # length 277
    "ToeSegmentation2": [(0, 1, 3)],  # length 343
    "Trace": [(0, 1, 3)],  # length 275
    "TwoLeadECG": [(0, 1, 2)],  # length 108
    "TwoPatterns": [(0, 1, 2)],  # length 128
    
    # U
    "UMD": [(0, 1, 2)],  # length 150
    "UWaveGestureLibraryAll": [(0, 1, 4)],  # length 945
    "UWaveGestureLibraryX": [(0, 1, 3)],  # length 315
    "UWaveGestureLibraryY": [(0, 1, 3)],
    "UWaveGestureLibraryZ": [(0, 1, 3)],
    
    # W
    "Wafer": [(0, 1, 2)],  # length 152
    "Wine": [(0, 1, 3)],  # length 234
    "WordSynonyms": [(0, 1, 3)],  # length 270
    "Worms": [(0, 1, 4)],  # length 900
    "WormsTwoClass": [(0, 1, 4)],
    
    # Y
    "Yoga": [(0, 1, 4)],  # length 426
}

def load_UCR(dataset, n_cluster, clustering, validation, cluster_method, weighting_method, distance_metric):
    train_file = os.path.join('../datasets/UCR', dataset, dataset + "_TRAIN.tsv")
    test_file = os.path.join('../datasets/UCR', dataset, dataset + "_TEST.tsv")
    train_df = pd.read_csv(train_file, sep='\t', header=None)
    trian_df_fill = train_df.fillna(0)
    test_df = pd.read_csv(test_file, sep='\t', header=None)
    train_array = np.array(trian_df_fill)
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

    # loss_weight_matrix initialization
    loss_weight_matrix = 0
    # Normalization for non-normalized datasets
    # To keep the amplitude information, we do not normalize values over
    # individual time series, but on the whole dataset
    cluster_labels, scaled_data, og_cluster_labels = None, None, None

    mean = np.nanmean(train)
    std = np.nanstd(train)
    train = (train - mean) / std
    test = (test - mean) / std
    
    # clustering is done on the normalised data in EXP_CLSF_PUBLIC_DATASETS.py
    train = train[..., np.newaxis]
    test = test[..., np.newaxis]
    if validation:
        valid = valid[..., np.newaxis]
        
    return train, train_labels, valid, valid_labels, test, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels



def load_UEA(dataset, n_cluster, clustering, validation, cluster_method, weighting_method, distance_metric):
    train_data = loadarff(f'../datasets/UEA/{dataset}/{dataset}_TRAIN.arff')[0]
    test_data = loadarff(f'../datasets/UEA/{dataset}/{dataset}_TEST.arff')[0]
    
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

    scaler = StandardScaler()
    scaler.fit(train_X.reshape(-1, train_X.shape[-1]))
    train_X = scaler.transform(train_X.reshape(-1, train_X.shape[-1])).reshape(train_X.shape)
    test_X = scaler.transform(test_X.reshape(-1, test_X.shape[-1])).reshape(test_X.shape)
    
    if validation:
        train_X, valid_X, train_y, valid_y = train_test_split(train_X, train_y, test_size=0.2, random_state=12)

    # loss_weight_matrix initialization (clustering is done in EXP_CLSF_PUBLIC_DATASETS.py)
    loss_weight_matrix = 0
    cluster_labels, scaled_data, og_cluster_labels = None, None, None
    
    labels = np.unique(train_y)
    transform = { k : i for i, k in enumerate(labels)}
    train_y = np.vectorize(transform.get)(train_y)
    test_y = np.vectorize(transform.get)(test_y)
    valid_y = np.vectorize(transform.get)(valid_y)

    return train_X, train_y, valid_X, valid_y, test_X, test_y, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels
    
def UEA_resample(dataset, clustering, num_cluster, validation, cluster_method, weighting_method, distance_metric, verbose= False):

    train, train_labels, valid, valid_labels, test, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = load_UEA(dataset,
                                                                                                                                                num_cluster,
                                                                                                                                                clustering,
                                                                                                                                                validation,
                                                                                                                                                cluster_method,
                                                                                                                                                weighting_method,
                                                                                                                                                distance_metric)
    if verbose is True :
        print("-------------------------")
        print("train : ")
        print(train.shape)
        print(train[ : 5, : 5, : 5])
        print()
        print("test : ")
        print(test.shape)
        print(test[ : 5, : 5, : 5])


    # resample
    sample_config = UEA_config[dataset]
    for each_config in sample_config:
        if dataset == "JapaneseVowels" :
            train = train[ : , : -1, :]
            test = test[ : , : -1, :]
        start, end, freq = each_config
        train[ : , : , start : end] = train[ : , range(0, train.shape[1], freq), start : end].repeat(freq, axis= 1)
        test[ : , : , start : end] = test[ : , range(0, test.shape[1], freq), start : end].repeat(freq, axis= 1)




    if verbose is True : 
        print("+++++++++++++++++++++++++")
        print("train : ")
        print(train.shape)
        print(train[ : 5, : 5, : 5])
        print()
        print("test : ")
        print(test.shape)
        print(test[ : 5, : 5, : 5])

    return train, train_labels, valid, valid_labels, test, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels

def UCR_resample(dataset, clustering, num_cluster, validation, cluster_method, weighting_method, distance_metric, verbose= False):

    train, train_labels, valid, valid_labels, test, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels = load_UCR(dataset,
                                                                                                                                                num_cluster,
                                                                                                                                                clustering,
                                                                                                                                                validation,
                                                                                                                                                cluster_method,
                                                                                                                                                weighting_method,
                                                                                                                                                distance_metric)
    if verbose is True :
        print("-------------------------")
        print("train : ")
        print(train.shape)
        print(train[ : 5, : 5, : 5])
        print()
        print("test : ")
        print(test.shape)
        print(test[ : 5, : 5, : 5])


    # resample
    sample_config = UCR_config[dataset]
    for each_config in sample_config:
        start, end, freq = each_config
        
        # subsample, repeat, and cut back to the original length
        sampled_train = train[:, range(0, train.shape[1], freq), start:end]
        repeated_train = sampled_train.repeat(freq, axis=1)
        train[:, :, start:end] = repeated_train[:, :train.shape[1], :]
        
        sampled_test = test[:, range(0, test.shape[1], freq), start:end]
        repeated_test = sampled_test.repeat(freq, axis=1)
        test[:, :, start:end] = repeated_test[:, :test.shape[1], :]


    if verbose is True : 
        print("+++++++++++++++++++++++++")
        print("train : ")
        print(train.shape)
        print(train[ : 5, : 5, : 5])
        print()
        print("test : ")
        print(test.shape)
        print(test[ : 5, : 5, : 5])

    return train, train_labels, valid, valid_labels, test, test_labels, loss_weight_matrix, cluster_labels, scaled_data, og_cluster_labels

