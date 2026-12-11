from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, wilcoxon

from src.helpers import binarize_fc_matrix


def load_subject_results(results_folder):
    results = {}
    for result_file in sorted(results_folder.glob("*_FCresults.npy")):
        subject_id = result_file.name.removesuffix("_FCresults.npy")
        results[subject_id] = np.load(result_file, allow_pickle=True).item()
    return results


def collect_measure_tensors(subject_results, measures, condition, segment):
    subject_ids = list(subject_results)
    if not subject_ids:
        raise ValueError("`subject_results` must contain at least one subject.")

    tensors = []
    for measure in measures:
        key = f"{condition}_{segment}_{measure}"
        tensor = np.stack([subject_results[subject_id][key] for subject_id in subject_ids])
        tensors.append(tensor)
    return tensors

def summarize_measure_comparison(tensors, binarization_threshold=None, fdr_control=True):
    if binarization_threshold is not None:
        tensors = [np.stack([binarize_fc_matrix(matrix, binarization_threshold) for matrix in tensor]) for tensor in tensors]

    means = [np.mean(tensor, axis=0) for tensor in tensors]
    significant_differences = [
        significance_matrix(tensors[first], tensors[second], fdr_control=fdr_control)
        for first, second in combinations(range(len(tensors)), 2)
    ]
    return means, significant_differences



def collect_condition_difference_tensor(subject_results, measure, segment):
    differences = []
    for subject_id, subject_result in subject_results.items():
        first_key = f"EC_{segment}_{measure}"
        second_key = f"EO_{segment}_{measure}"
        difference_key = f"difference_{segment}_{measure}"

        if first_key in subject_result and second_key in subject_result:
            differences.append(subject_result[first_key] - subject_result[second_key])
        elif difference_key in subject_result:
            differences.append(subject_result[difference_key])
        else:
            raise KeyError(
                f"Subject '{subject_id}' has neither '{first_key}'/'{second_key}' nor '{difference_key}'."
            )

    if not differences:
        raise ValueError("`subject_results` must contain at least one subject.")
    return np.stack(differences)


def summarize_condition_difference(differences, fdr_control=True):
    return np.mean(differences, axis=0), significance_matrix(differences, fdr_control=fdr_control)


def significance_matrix(samples, comparison=None, fdr_control=True):
    if comparison is None:
        _, p_values = wilcoxon(samples, alternative="two-sided")
    else:
        _, p_values = wilcoxon(samples, comparison, alternative="two-sided")

    if fdr_control:
        valid = ~np.isnan(p_values)
        p_values[valid] = false_discovery_control(p_values[valid], method="bh")

    significant = np.zeros_like(p_values)
    significant_mask = p_values < 0.05
    significant[significant_mask] = 1 - p_values[significant_mask]
    return significant
