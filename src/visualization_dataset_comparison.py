import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from .helpers import get_measure_name


def plot_across_dataset_correlations(
    FC_results_folder, across_dataset_correlations, FC_measure_list, condition, dataset_names, binarization_threshold, save=False
):

    fig = plt.figure(figsize=(3, 2.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 0.05], wspace=0.1)
    ax = fig.add_subplot(grid[0, 0])
    colorbar_ax = fig.add_subplot(grid[0, -1])

    image = ax.imshow(across_dataset_correlations, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(
        range(len(FC_measure_list)), labels=[get_measure_name(i) for i in FC_measure_list],
    )
    ax.set_yticks(range(len(FC_measure_list)), labels=[get_measure_name(i) for i in FC_measure_list])
    ax.tick_params(axis="both")
    ax.set_xlabel(f"{dataset_names[0]} Dataset", labelpad=10)
    ax.set_ylabel(f"{dataset_names[1]} Dataset")
    ax.set_title(f" {dataset_names[0]} vs {dataset_names[1]} | {condition}")
    for row in range(len(FC_measure_list)):
        for column in range(len(FC_measure_list)):
            value = across_dataset_correlations[row, column]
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
