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


def collect_measure_tensors(subject_results, metrics, condition, segment):
    subject_ids = list(subject_results)
    if not subject_ids:
        raise ValueError("`subject_results` must contain at least one subject.")

    tensors = []
    for metric in metrics:
        key = f"{condition}_{segment}_{metric}"
        tensor = np.stack([subject_results[subject_id][key] for subject_id in subject_ids])
        tensors.append(tensor)
    return tensors


def collect_condition_difference_tensor(
    subject_results, metric, segment,
):
    differences = []
    for subject_id, subject_result in subject_results.items():
        first_key = f"EC_{segment}_{metric}"
        second_key = f"EO_{segment}_{metric}"
        difference_key = f"difference_{segment}_{metric}"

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


def summarize_measure_comparison(metric_tensors, fdr_control=True, binarize_percentage=None):
    if binarize_percentage is not None:
        metric_tensors = [np.stack([binarize_fc_matrix(matrix, binarize_percentage) for matrix in tensor]) for tensor in metric_tensors]

    means = [np.mean(tensor, axis=0) for tensor in metric_tensors]
    significant_differences = [
        significance_matrix(metric_tensors[first], metric_tensors[second], fdr_control=fdr_control)
        for first, second in combinations(range(len(metric_tensors)), 2)
    ]
    return means, significant_differences


def summarize_condition_difference(differences, fdr_control=True):
    return np.mean(differences, axis=0), significance_matrix(differences, fdr_control=fdr_control)