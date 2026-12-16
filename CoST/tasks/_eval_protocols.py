from sklearn.model_selection import train_test_split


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