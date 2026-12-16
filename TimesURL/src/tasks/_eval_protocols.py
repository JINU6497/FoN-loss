import os
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, train_test_split

def fit_svm(train_features, train_y, search=True, MAX_SAMPLES=10000):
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
    # optional: SVM_GAMMA=scale replaces the gamma grid with sklearn's gamma='scale' (same C grid)
    if os.environ.get('SVM_GAMMA', '') == 'scale':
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

def fit_lr(features, y, MAX_SAMPLES=100000):
    # If the training set is too large, subsample MAX_SAMPLES examples
    if features.shape[0] > MAX_SAMPLES:
        split = train_test_split(
            features, y,
            train_size=MAX_SAMPLES, random_state=0, stratify=y
        )
        features = split[0]
        y = split[2]
        
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            random_state=0,
            max_iter=1000000,
            multi_class='ovr'
        )
    )
    pipe.fit(features, y)
    return pipe

def fit_knn(features, y):
    pipe = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=1)
    )
    pipe.fit(features, y)
    return pipe

def fit_ridge(train_features, train_y, valid_features, valid_y, MAX_SAMPLES=100000):
    # Subsampling
    from sklearn.linear_model import RidgeCV
    if train_features.shape[0] > MAX_SAMPLES:
        split = train_test_split(train_features, train_y, 
                                train_size=MAX_SAMPLES, random_state=0)
        train_features, train_y = split[0], split[2]
    
    # RidgeCV selects alpha by 3-fold cross-validation on the training set
    alphas = [0.1, 1, 10, 100, 1000]
    lr = RidgeCV(alphas=alphas, cv=3, scoring='neg_mean_squared_error')
    lr.fit(train_features, train_y)
    
    print(f"Best alpha: {lr.alpha_}")
    return lr
