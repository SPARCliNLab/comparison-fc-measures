import numpy as np

import mne

from scipy.spatial.distance import squareform, pdist

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_mutual_info_score

def get_electrodes_distance(montage_name, exclude=None):
    montage = mne.channels.make_standard_montage(montage_name)
    ch_pos = montage.get_positions()['ch_pos']
    
    exclude = set(exclude) if exclude is not None else set()

    ch_names = [name for name in ch_pos if name not in exclude]
    coords = np.array([ch_pos[name] for name in ch_names])
    dist_matrix = squareform(pdist(coords))

    return dist_matrix

def _build_feature_matrix(data, file_name, conditions, data_types, measure, n_channels, electrodes_distance, threshold):
    X, labels = [], []
    for condition in conditions:
        for data_type in data_types:
            key = f'{condition}_{data_type}_{measure}' 
            if key not in data:
                raise KeyError(f"Missing key '{key}' in subject '{file_name}'")
                
            conn_matrix = data[key]
            conn_matrix = conn_matrix[n_channels, n_channels]

            # Remove closest threshold% of electrode pairs
            mask = np.tril(np.ones(conn_matrix.shape), k=-1).astype(bool)
            dist_vals = electrodes_distance[mask]

            q_percentile = np.percentile(dist_vals, threshold)
            matrix_filtered = conn_matrix.copy()
            matrix_filtered[electrodes_distance < q_percentile] = 0

            # Vectorise lower triangle (excluding diagonal)
            idx = np.tril_indices_from(matrix_filtered, k=-1)
            X.append(matrix_filtered[idx])
            labels.append(condition)

    return np.array(X), np.array(labels)

def _ami_clustering(X, true_labels, linkage, standardize=False):

    valid_features = ~np.isnan(X).any(axis=0)
    X = X[:, valid_features]

    if X.shape[1] == 0:
        raise ValueError("No features without NaNs remain for clustering.")
    if X.shape[0] < 2:
        raise ValueError(f"Need at least 2 samples for clustering; found {X.shape[0]}.")
    
    if standardize:
        X = StandardScaler().fit_transform(X)

    clus_kwargs = dict(n_clusters=2, linkage=linkage)
    model = AgglomerativeClustering(**clus_kwargs)
    pred_labels = model.fit_predict(X)

    ami = adjusted_mutual_info_score(true_labels, pred_labels)

    return ami

def get_ami_per_measure(data, file_name, measures, conditions, data_types, n_channels, electrodes_distance, threshold):
    
    ami_per_measure = {}
    for measure in measures:
        X, true_labels = _build_feature_matrix(data, file_name, conditions, data_types, measure, n_channels, electrodes_distance, threshold)
        ami = _ami_clustering(X, true_labels, linkage='ward')
        ami_per_measure[measure] = ami
        
    return ami_per_measure
