import numpy as np


def compute_within_dataset_correlations(mean_fc_matrices, FC_measure_list):

    correlations = np.zeros((len(FC_measure_list), len(FC_measure_list)))
    for row_idx in range(len(FC_measure_list)):
        row_matrix = mean_fc_matrices[row_idx]
        lower_triangle = np.tril_indices_from(row_matrix, k=-1)
        row_vector = row_matrix[lower_triangle]
        
        for column_idx in range(len(FC_measure_list)):
            column_matrix = mean_fc_matrices[column_idx]
            column_vector = column_matrix[lower_triangle]

            correlations[row_idx, column_idx] = np.corrcoef(
                    row_vector, column_vector
                )[0, 1]

    return correlations


def compute_across_dataset_correlations(mean_fc_matrices_dict, FC_measure_list):

    datasets = list(mean_fc_matrices_dict.keys())

    correlations = np.zeros((len(FC_measure_list), len(FC_measure_list)))
    for row_idx in range(len(FC_measure_list)):
        row_matrix = mean_fc_matrices_dict[datasets[0]][row_idx]
        lower_triangle = np.tril_indices_from(row_matrix, k=-1)
        row_vector = row_matrix[lower_triangle]
        
        for column_idx in range(len(FC_measure_list)):
            column_matrix = mean_fc_matrices_dict[datasets[1]][column_idx]
            column_vector = column_matrix[lower_triangle]

            correlations[row_idx, column_idx] = np.corrcoef(
                    row_vector, column_vector
                )[0, 1]

    return correlations