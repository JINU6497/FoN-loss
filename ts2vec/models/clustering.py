import os
from tslearn.clustering import TimeSeriesKMeans
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import cdist
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.metrics import dtw
import numpy as np


def get_k_means_cluster_pos_dist(data, distance_metric, n_cluster, cluster_method='kmeans', weighting_method='original', hierarchical_linkage='average'):
    """
    Clusters the raw training data and builds the Anchor-to-Sample weight matrix of FoN loss.

    data: numpy array of clustering vectors, (N, T, F) or (N, T)
    distance_metric: 'euclidean' or 'dtw'
    n_cluster: number of clusters C
    cluster_method: 'kmeans', 'hierarchical', or 'gmm'
    weighting_method: 'original' (Eq. 3 of the paper), 'random', 'random_seed<k>', or 'reverse'
    Returns the cluster labels, the (C, C) weight matrix, and the z-normalised clustering data.
    """
    # z-normalise every clustering vector separately
    scaler = TimeSeriesScalerMeanVariance()
    scaled_data = scaler.fit_transform(data)
    # FON_CLUSTER_NORM=global z-normalises every position of the clustering vector with the
    # mean/std computed across all training clustering vectors (dimension-wise), instead of normalising
    # each clustering vector separately (default 'instance', the setting of the paper).
    if os.environ.get('FON_CLUSTER_NORM', 'instance') == 'global':
        from tslearn.utils import to_time_series_dataset
        raw = to_time_series_dataset(np.asarray(data, dtype=float))
        flat = raw.reshape(raw.shape[0], -1)
        mu, sd = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
        sd[~(sd > 0)] = 1.0
        scaled_data = ((flat - mu) / sd).reshape(raw.shape)
        scaled_data = np.nan_to_num(scaled_data, nan=0.0)
        print('Clustering normalisation: global (dimension-wise)')

    if cluster_method == 'kmeans':
        kmeans = TimeSeriesKMeans(
        n_clusters=n_cluster,
        metric=distance_metric if distance_metric in ['dtw', 'euclidean', 'softdtw'] else 'euclidean',
        max_iter=300,
        tol=1e-6,
        n_init=30,
        verbose=True,
        random_state=42,
        init='k-means++'
        )
        labels = kmeans.fit_predict(scaled_data)
        cluster_centroids = kmeans.cluster_centers_

    elif cluster_method == 'hierarchical':
        # agglomerative clustering on the flattened (N, T*F) vectors; centroids are the cluster means
        reshaped_data = scaled_data.reshape(scaled_data.shape[0], -1)
        model = AgglomerativeClustering(n_clusters=n_cluster, linkage=hierarchical_linkage)
        labels = model.fit_predict(reshaped_data)
        cluster_centroids = np.zeros((n_cluster, scaled_data.shape[1], scaled_data.shape[2]))
        for i in range(n_cluster):
            cluster_centroids[i] = np.mean(scaled_data[labels == i], axis=0)

    elif cluster_method == 'gmm':
        gmm = GaussianMixture(
        n_components=n_cluster,
        covariance_type='diag',   # 'diag' instead of 'full' to fit the memory of high-dimensional UEA datasets
        n_init=50,
        init_params='kmeans',
        reg_covar=1e-7,
        max_iter=1000,
        tol=1e-7,
        random_state=42
        )
        labels = gmm.fit_predict(scaled_data.reshape(scaled_data.shape[0], -1))
        cluster_centroids = gmm.means_.reshape(n_cluster, scaled_data.shape[1], scaled_data.shape[2])

    # Compute distances between cluster centroids
    cluster_distances = np.zeros((n_cluster, n_cluster))

    if distance_metric == 'dtw':
        for i in range(n_cluster):
            for j in range(n_cluster):
                if i != j:
                    cluster_distances[i][j] = dtw(cluster_centroids[i], cluster_centroids[j])
                else:
                    cluster_distances[i][j] = 0
    else:
        # distances between the flattened centroids
        cluster_distances = cdist(cluster_centroids.reshape(n_cluster, -1), 
                                  cluster_centroids.reshape(n_cluster, -1), 
                                  metric=distance_metric)
    
    epsilon = 0.0001
    
    def original_weight_matrix(distances):
        # Eq. (3) of the paper: inverse distances, scaled so that the off-diagonal weights of each row average to 1
        weight_matrix = np.zeros_like(distances)
        for i in range(n_cluster):
            for j in range(n_cluster):
                if i != j and distances[i][j] > 0:
                    weight_matrix[i][j] = 1.0 / (distances[i][j] + epsilon)
        for i in range(n_cluster):
            row_sum = weight_matrix[i].sum() - weight_matrix[i, i]
            if row_sum > 0:
                weight_matrix[i] *= (n_cluster - 1) / row_sum
        np.fill_diagonal(weight_matrix, 1.0)
        return weight_matrix

    # Apply weighting method
    if weighting_method == 'original':
        cluster_distances = original_weight_matrix(cluster_distances)
    elif weighting_method == 'random' or weighting_method.startswith('random_seed'):
        if weighting_method.startswith('random_seed'):
            seed_text = weighting_method.replace('random_seed', '', 1)
            random_seed = int(seed_text) if seed_text else 42
        else:
            random_seed = 42
        rng = np.random.default_rng(random_seed)
        random_weights = rng.random(cluster_distances.shape)
        cluster_distances = (random_weights + random_weights.T) / 2
        np.fill_diagonal(cluster_distances, 1.0)
    elif weighting_method == 'reverse':
        original_weights = original_weight_matrix(cluster_distances)
        off_diag = original_weights[~np.eye(n_cluster, dtype=bool)]
        cluster_distances = off_diag.max() + off_diag.min() - original_weights
        np.fill_diagonal(cluster_distances, 1.0)

    np.fill_diagonal(cluster_distances, 1)
    
    if np.isnan(cluster_distances).any():
        print("Warning: NaN detected in cluster_distances")
        cluster_distances = np.nan_to_num(cluster_distances, nan=1)
        
    loss_weight_matrix = cluster_distances
    return labels, loss_weight_matrix, scaled_data
