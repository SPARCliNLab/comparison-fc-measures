import numpy as np

from scipy import stats
from statsmodels.stats.multitest import multipletests  # TODO: why not using scipy?
from collections import defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_mutual_info_score

# ----------------------------------------------------------------------------
# Stats functions
# ----------------------------------------------------------------------------
def load_subjects_file(data_dir):
    files = sorted(data_dir.glob('*_FCresults.npy'))

    subjs_data = {}
    for subj_file in files:
        subj_id = subj_file.stem.replace('_FCresults', '')

        data = np.load(subj_file, allow_pickle=True).item()

        subjs_data[subj_id] = data

    return subjs_data

def run_wilcoxon(EO_stack, EC_stack, n_channels, edge_i, edge_j):
    stats_matrix = np.full((n_channels, n_channels), np.nan)
    pval_matrix = np.full((n_channels, n_channels), np.nan)

    pvalues = []
    edge_indices = []
    for k, (i, j) in enumerate(zip(edge_i, edge_j)):
        EO_edge = EO_stack[:, i, j]
        EC_edge = EC_stack[:, i, j]

        diff = EO_edge - EC_edge

        # Remove subjects with NaN/Inf
        if np.sum(diff !=0) < 2:
            continue

        #w, p = stats.wilcoxon(EO_edge, EC_edge, alternative='two-sided')
        w, p = stats.wilcoxon(diff, alternative='two-sided')
        
        stats_matrix[i, j] = w
        stats_matrix[j, i] = w
        pval_matrix[i, j] = p
        pval_matrix[j, i] = p

        pvalues.append(p)
        edge_indices.append(k)

    return stats_matrix, pval_matrix, pvalues, edge_indices

def run_fdr_correction(pvalues, alpha, edge_indices, edge_i, edge_j, n_channels):
    pval_fdr_matrix = np.full((n_channels, n_channels), np.nan)

    if len(pvalues) > 0:
        pvalues = np.asarray(pvalues)
        _, corrected_pvalues, _, _ = multipletests(pvalues, alpha=alpha, method='fdr_bh') # Benjamini/Hochberg (non-negative)
        
        for k, corrected_pvalue in zip(edge_indices, corrected_pvalues):
            i = edge_i[k]
            j = edge_j[k]

            pval_fdr_matrix[i, j] = corrected_pvalue
            pval_fdr_matrix[j, i] = corrected_pvalue

    return pval_fdr_matrix

def main_wilcoxon(data_dir, data_types, measures, channel_idx, alpha):
    subjs_data = load_subjects_file(data_dir)

    stats_results = defaultdict(dict)
    for data_type in data_types:
        for measure in measures:
            EO_key = f'EO_{data_type}_{measure}'
            EC_key = f'EC_{data_type}_{measure}'

            EO_data = []
            EC_data = []
            subjs_id = []
            for subj_id, data in subjs_data.items():
                EO_matrix = np.asarray(data[EO_key][channel_idx, channel_idx], dtype=float)
                EC_matrix = np.asarray(data[EC_key][channel_idx, channel_idx], dtype=float)

                EO_data.append(EO_matrix)
                EC_data.append(EC_matrix)
                subjs_id.append(subj_id)
        
            # Stack data: (n_subjects, n_channels, n_channels)
            EO_stack = np.stack(EO_data, axis=0)
            EC_stack = np.stack(EC_data, axis=0)

            n = channel_idx.stop - channel_idx.start
            edge_i, edge_j = np.tril_indices(n, k=-1)

            # Wilcoxon test
            _, pvals_matrix, pvalues, edge_indices = run_wilcoxon(EO_stack, EC_stack, n, edge_i, edge_j)

            # FDR correction
            pvals_fdr_matrix = run_fdr_correction(pvalues, alpha, edge_indices, edge_i, edge_j, n)

            stats_results[f'{data_type}_{measure}']['wilcoxon_pvalues'] = pvals_matrix
            stats_results[f'{data_type}_{measure}']['wilcoxon_pvalues_fdr'] = pvals_fdr_matrix

            print(f'Computation for: {data_type} {measure} done!')
    
    return stats_results

def create_fraction_binary_masks(stats_results, stats_key, fraction):

    fraction_masks = {}
    for key in stats_results:
        pvals_matrix = stats_results[key][stats_key]

        # Get lower triangle (excluding the diagonal)
        n = pvals_matrix.shape[0]
        tril_indices = np.tril_indices(n, k=-1)
        lower_pvals_matrix = pvals_matrix[tril_indices]

        # Select fraction of smallest values
        n_select = int(np.ceil(fraction * len(lower_pvals_matrix)))
        smallest_idx = np.argsort(lower_pvals_matrix)[:n_select]

        # Create binary mask
        rows = tril_indices[0][smallest_idx]
        cols = tril_indices[1][smallest_idx]

        mask = np.zeros_like(pvals_matrix, dtype=bool)
        mask[rows, cols] = True
        mask = mask | mask.T # Mirror mask to make it symmetric again

        fraction_masks[key] = mask

    return fraction_masks

# ----------------------------------------------------------------------------
# Clustering functions
# ----------------------------------------------------------------------------
def _build_feature_matrix(data, file_name, conditions, data_types, measure, n_channels, binary_masks, binary_masks_type):
    X, labels = [], []
    for condition in conditions:
        for data_type in data_types:
            key = f'{condition}_{data_type}_{measure}' 
            if key not in data:
                raise KeyError(f"Missing key '{key}' in subject '{file_name}'")
                
            conn_matrix = data[key]
            conn_matrix = conn_matrix[n_channels, n_channels]

            # Get the X% of the most significant
            if binary_masks_type == 'segment-wise':
                binary_mask = binary_masks[f'{data_type}_{measure}']
            elif binary_masks_type == 'concat-wise':
                binary_mask = binary_masks[f'concat_{measure}']

            matrix_filtered = np.where(binary_mask, conn_matrix, 0)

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

def get_ami_per_measure(data, file_name, measures, conditions, data_types, n_channels, binary_masks, binary_masks_type):
    
    ami_per_measure = {}
    for measure in measures:
        X, true_labels = _build_feature_matrix(data, file_name, conditions, data_types, measure, n_channels, binary_masks, binary_masks_type)
        ami = _ami_clustering(X, true_labels, linkage='ward')
        ami_per_measure[measure] = ami
        
    return ami_per_measure
