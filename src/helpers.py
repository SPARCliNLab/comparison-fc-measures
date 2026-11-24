import numpy as np


def vectorize_FC_matrix(FC):
    """
    given a FC matrix, return lower triangular elements as a vector excluding the diagonals.

    Code modified from: https://github.com/makto-toruk/FC_geodesic/blob/master/utils/distance_FC/distance_FC.py.
    """

    vec = []
    for row_idx in range(1, FC.shape[0]):
        for col_idx in range(row_idx):
            vec.append(FC[row_idx, col_idx])

    return np.asarray(vec)


def binarize_fc_matrix(FC_matrix, percentage):
    """
    Binarize a functional connectivity (FC) matrix by keeping only the strongest connections of the lower triangular matrix based on a specified percentage.
    """

    vec = vectorize_FC_matrix(np.tril(FC_matrix, -1))
    vec_abs_sorted = -np.sort(-np.abs(vec))  # sort abs values in descending order
    threshold_value = vec_abs_sorted[int(percentage * len(vec_abs_sorted))]
    binarized_matrix = np.zeros_like(FC_matrix)
    binarized_matrix[np.abs(FC_matrix) > threshold_value] = 1

    return binarized_matrix


def is_lower_triangular_matrix(matrix):
    return bool(np.allclose(np.triu(matrix, k=0), 0))


def reorder_channels(FC_matrix, channel_names, new_order):
    if FC_matrix.ndim != 2 or FC_matrix.shape[0] != FC_matrix.shape[1]:
        raise ValueError("`FC_matrix` must be square.")

    if is_lower_triangular_matrix(FC_matrix):
        FC_matrix = FC_matrix + np.tril(FC_matrix, k=-1).T
    elif not np.allclose(FC_matrix, FC_matrix.T):
        raise ValueError("`FC_matrix` must be symmetric or lower triangular.")

    indices = [channel_names.index(channel) for channel in new_order]
    reordered_matrix = FC_matrix[np.ix_(indices, indices)]
    return np.tril(reordered_matrix, k=-1)


def get_measure_name(FC_measure):
    if FC_measure == "coh":
        title = "Coh"
    elif FC_measure == "plv":
        title = "PLV"
    elif FC_measure == "absimcoh":
        title = "|iCoh|"
    elif FC_measure == "pli":
        title = "PLI"
    elif FC_measure == "wpli":
        title = "wPLI"

    return title
