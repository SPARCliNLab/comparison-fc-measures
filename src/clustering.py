import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_mutual_info_score

def _build_feature_matrix(data, file_name, conditions, data_types, measure, channel_idx):
    X, labels = [], []
    for condition in conditions:
        for data_type in data_types:
            key = f'{condition}_{data_type}_{measure}' 
            if key not in data:
                raise KeyError(f"Missing key '{key}' in subject '{file_name}'")
                
            conn_matrix = data[key]
            conn_matrix = conn_matrix[channel_idx, channel_idx]

            idx = np.tril_indices_from(conn_matrix, k=-1)       # Vectorise lower triangle (excluding diagonal)

            X.append(conn_matrix[idx])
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

def get_ami_per_measure(data, file_name, measures, conditions, data_types, channel_idx):
    
    ami_per_measure = {}
    for measure in measures:
        X, true_labels = _build_feature_matrix(data, file_name, conditions, data_types, measure, channel_idx)
        ami = _ami_clustering(X, true_labels, linkage='ward')
        ami_per_measure[measure] = ami
        
    return ami_per_measure