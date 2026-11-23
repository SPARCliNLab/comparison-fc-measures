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


def get_metric_name(FC_metric):
    if FC_metric == "coh":
        title = "Coh"
    elif FC_metric == "plv":
        title = "PLV"
    elif FC_metric == "absimcoh":
        title = "|iCoh|"
    elif FC_metric == "pli":
        title = "PLI"
    elif FC_metric == "wpli":
        title = "wPLI"

    return title

