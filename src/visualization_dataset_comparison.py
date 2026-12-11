import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from .helpers import get_measure_name


def plot_across_dataset_correlations(
    FC_results_folder, across_dataset_correlations, FC_measure_list, datasets, binarization_threshold, save=False
):

    fig = plt.figure(figsize=(6.5, 2.5))
    grid = fig.add_gridspec(1, len(across_dataset_correlations) + 2, width_ratios=[1, 0.25, 1, 0.05], wspace=0.1)
    axes = [fig.add_subplot(grid[0, idx]) for idx in [0, 2]]
    colorbar_ax = fig.add_subplot(grid[0, -1])

    for condition_idx, condition in enumerate(across_dataset_correlations):
        ax = axes[condition_idx]
        image = ax.imshow(across_dataset_correlations[condition], vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(
            range(len(FC_measure_list)), labels=[get_measure_name(i) for i in FC_measure_list], rotation=45, ha="right"
        )
        ax.set_yticks(range(len(FC_measure_list)), labels=[get_measure_name(i) for i in FC_measure_list])
        ax.tick_params(axis="both")
        ax.set_xlabel(f"{datasets[0]} Dataset")
        ax.set_ylabel(f"{datasets[1]} Dataset")
        ax.set_title(f" {datasets[0]} vs {datasets[1]} | {condition}")
        for row in range(len(FC_measure_list)):
            for column in range(len(FC_measure_list)):
                value = across_dataset_correlations[condition][row, column]
                label = f"{value:.2f}" if np.isfinite(value) else ""
                ax.text(column, row, label, ha="center", va="center")

    colorbar = fig.colorbar(image, cax=colorbar_ax, location="right", ticks=np.linspace(-1, 1, 5))
    colorbar.set_label("Pearson correlation")

    if save:
        Path(FC_results_folder, "plots").mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(
                FC_results_folder, "plots", f"across_dataset_network_pattern_correlations_{binarization_threshold}.png"
            ),
            dpi=1000,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        print(f"Saved across-dataset correlation.")

    # if binarization_threshold is not None:
    #     fig.suptitle(
    #         f"Correlation of average connectivity matrices: {datasets[0]} and {datasets[1]} datasets (binarization threshold: {binarization_threshold:.2f})"
    #     )
    # else:
    #     fig.suptitle(f"Correlation of average connectivity matrices: {datasets[0]} and {datasets[1]} datasets")

    plt.show()


def plot_within_dataset_correlations(
    FC_results_folder, within_dataset_correlations, FC_measure_list, conditions, binarization_threshold, save=False
):

    fig = plt.figure(figsize=(6.5, 6))
    grid = fig.add_gridspec(
        3,
        len(within_dataset_correlations) + 2,
        width_ratios=[1, 0.2, 1, 0.05],
        height_ratios=[1, 0.3, 1],
        hspace=0.1,
        wspace=0.1,
    )
    colorbar_ax = fig.add_subplot(grid[:, -1])

    for dataset_idx, (dataset) in enumerate(within_dataset_correlations):
        for condition_idx, condition in enumerate(conditions):
            correlations = within_dataset_correlations[dataset][condition]
            ax = fig.add_subplot(grid[2 * dataset_idx, 2 * condition_idx])
            image = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(
                range(len(FC_measure_list)),
                labels=[get_measure_name(i) for i in FC_measure_list],
                rotation=45,
                ha="right",
            )
            ax.set_yticks(range(len(FC_measure_list)), labels=[get_measure_name(i) for i in FC_measure_list])
            ax.tick_params(axis="both")
            ax.set_title(f"{dataset} | {condition}")
            
            for row in range(len(FC_measure_list)):
                for column in range(len(FC_measure_list)):
                    value = correlations[row, column]
                    label = f"{value:.2f}" if np.isfinite(value) else "n/a"
                    ax.text(column, row, label, ha="center", va="center")

    colorbar = fig.colorbar(image, cax=colorbar_ax, ticks=np.linspace(-1, 1, 5))
    colorbar.set_label("Pearson correlation")

    if save:
        Path(FC_results_folder, "plots").mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(
                FC_results_folder, "plots", f"within_dataset_network_pattern_correlations_{binarization_threshold}.png"
            ),
            dpi=1000,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        print(f"Saved within-dataset correlation.")

    if binarization_threshold is not None:
        fig.suptitle(
            f"Within-dataset similarity of binarized network patterns (binarization threshold: {binarization_threshold:.0%})",
        )
    else:
        fig.suptitle(f"Within-dataset similarity of network patterns")

    plt.show()
