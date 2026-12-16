"""SoftCLT helpers ported from https://github.com/seunghan96/softclt (softclt_ts2vec/utils_distance_matrix.py,
datautils.normalize_TS, train.densify).

Differences from the official code (both are bug fixes needed to run multivariate data):
* The official multivariate path calls `assert type=='DTW'` (the builtin `type`), which always fails.
* The official MTS min-max normalisation reduces over the wrong axis for (N, T, D) arrays. Here every
  instance is min-max normalised per channel over its own (non-missing) time steps, as in the UTS path.
"""
import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series_dataset


def cache_path(cache_dir, loader, dataset):
    d = os.path.join(cache_dir, loader, dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, 'DTW_sim.npy')


def _normalise_rows(x):
    """x: (N, T, D) with NaN padding -> list of (T_i, D) min-max normalised series."""
    out = []
    for row in x:
        keep = ~np.isnan(row).all(axis=-1)
        r = np.nan_to_num(row[keep], nan=0.0)
        mn, mx = r.min(axis=0, keepdims=True), r.max(axis=0, keepdims=True)
        out.append((r - mn) / (mx - mn + 1e-6))
    return out


def sim_from_dist(dist_mat):
    """Exactly the post-processing of the official save_sim_mat."""
    dist_mat = dist_mat.copy()
    n = dist_mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    dist_mat[np.diag_indices(n)] = dist_mat[mask].min()
    dist_mat = MinMaxScaler(feature_range=(0, 1)).fit_transform(dist_mat)
    return 1 - dist_mat


def compute_and_save_sim(prepared_train, path, n_jobs=None):
    n_jobs = n_jobs or int(os.environ.get('SOFTCLT_NJOBS', '4'))
    series = _normalise_rows(prepared_train)
    ds = to_time_series_dataset(series)
    print(f'DTW: {ds.shape[0]} series, max length {ds.shape[1]}, dims {ds.shape[2]}, n_jobs={n_jobs}', flush=True)
    dist = cdist_dtw(ds, n_jobs=n_jobs)
    sim = sim_from_dist(dist)
    np.save(path, sim.astype(np.float32))
    print('saved', path, sim.shape, flush=True)
    return sim


def soft_assignments(sim_mat, tau_inst, alpha=0.5):
    """densify(-dist, tau, alpha) from the official train.py, with dist = 1 - sim."""
    x = -(1 - sim_mat)
    return ((2 * alpha) / (1 + np.exp(-tau_inst * x))) + (1 - alpha) * np.eye(x.shape[0])
