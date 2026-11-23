import numpy as np
from scipy.special import binom
from scipy.stats import wilcoxon, false_discovery_control
from pathlib import Path
import itertools


import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba, Normalize

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import colormaps
import matplotlib.patches as mpatches

from mne.viz import plot_topomap
from mne import create_info
from mne.channels import make_standard_montage
from mne.channels.layout import _find_topomap_coords

from src.helpers import get_metric_name

# channel info
desired_channel_order = [
    "E21",
    "E25",
    "E22",
    "E32",
    "E26",
    "E18",
    "E23",
    "E27",
    "E19",
    "E33",
    "E24",  # 11 Left frontal
    "E15",
    "E16",
    "E11",  # 3 Shared by left and right frontal
    "E14",
    "E8",
    "E9",
    "E1",
    "E2",
    "E10",
    "E3",
    "E4",
    "E123",
    "E122",
    "E124",  # 11 Right frontal
    "E12",
    "E28",
    "E20",
    "E13",
    "E29",
    "E35",
    "E7",
    "E30",
    "E36",
    "E41",
    "E31",
    "E37",
    "E42",
    "E47",
    "E54",
    "E53",  # 16 Left central
    "E6",
    "E55",  # 2 Shared by left and right central
    "E5",
    "E118",
    "E117",
    "E112",
    "E111",
    "E110",
    "E106",
    "E105",
    "E104",
    "E103",
    "E80",
    "E87",
    "E93",
    "E98",
    "E79",
    "E86",  # 16 Right central
    "E38",
    "E43",
    "E34",
    "E44",
    "E39",
    "E40",
    "E49",
    "E45",
    "E46",
    "E50",
    "E56",
    "E57",
    "E63",  # 13 Left temporal
    "E121",
    "E120",
    "E116",
    "E114",
    "E115",
    "E109",
    "E113",
    "E108",
    "E102",
    "E101",
    "E107",
    "E100",
    "E99",  # 13 Right temporal
    "E51",
    "E52",
    "E61",
    "E60",
    "E58",
    "E59",  # 6 Left parietal
    "E62",  # 1 Shared by left and right parietal
    "E97",
    "E92",
    "E78",
    "E85",
    "E96",
    "E91",  # 6 Right parietal
    "E67",
    "E66",
    "E71",
    "E64",
    "E65",
    "E70",
    "E69",
    "E74",  # 8 Left occipital
    "E72",
    "E75",  # 2 Shared by left and right occipital
    "E77",
    "E84",
    "E76",
    "E90",
    "E95",
    "E83",
    "E89",
    "E82",  # 8 Right occipital
]

# define colors for brain regions
frontal_color = "C0"
central_color = "C1"
temporal_color = "C2"
parietal_color = "C3"
occipital_color = "C4"
rest_color = "C5"


# for FC matrices
tick_colors = {
    "frontal": {
        "ticks": [
            "E21",
            "E25",
            "E22",
            "E32",
            "E26",
            "E18",
            "E23",
            "E27",
            "E19",
            "E33",
            "E24",
            "E15",
            "E16",
            "E11",
            "E14",
            "E8",
            "E9",
            "E1",
            "E2",
            "E10",
            "E3",
            "E4",
            "E123",
            "E122",
            "E124",
        ],
        "color": frontal_color,
    },
    "central": {
        "ticks": [
            "E12",
            "E28",
            "E20",
            "E13",
            "E29",
            "E35",
            "E7",
            "E30",
            "E36",
            "E41",
            "E31",
            "E37",
            "E42",
            "E47",
            "E54",
            "E53",
            "E6",
            "E55",
            "E5",
            "E118",
            "E117",
            "E112",
            "E111",
            "E110",
            "E106",
            "E105",
            "E104",
            "E103",
            "E80",
            "E87",
            "E93",
            "E98",
            "E79",
            "E86",
        ],
        "color": central_color,
    },
    "temporal": {
        "ticks": [
            "E38",
            "E43",
            "E34",
            "E44",
            "E39",
            "E40",
            "E49",
            "E45",
            "E46",
            "E50",
            "E56",
            "E57",
            "E63",
            "E121",
            "E120",
            "E116",
            "E114",
            "E115",
            "E109",
            "E113",
            "E108",
            "E102",
            "E101",
            "E107",
            "E100",
            "E99",
        ],
        "color": temporal_color,
    },
    "parietal": {
        "ticks": [
            "E51",
            "E52",
            "E61",
            "E60",
            "E58",
            "E59",
            "E62",
            "E97",
            "E92",
            "E78",
            "E85",
            "E96",
            "E91",
        ],
        "color": parietal_color,
    },
    "occipital": {
        "ticks": [
            "E67",
            "E66",
            "E71",
            "E64",
            "E65",
            "E70",
            "E69",
            "E74",
            "E72",
            "E75",
            "E77",
            "E84",
            "E76",
            "E90",
            "E95",
            "E83",
            "E89",
            "E82",
        ],
        "color": occipital_color,
    },
}

fc_node_colors = (
    [frontal_color] * 11
    + [frontal_color] * 3
    + [frontal_color] * 11
    + [central_color] * 16
    + [central_color] * 2
    + [central_color] * 16
    + [temporal_color] * 13
    + [temporal_color] * 13
    + [parietal_color] * 6
    + [parietal_color] * 1
    + [parietal_color] * 6
    + [occipital_color] * 8
    + [occipital_color] * 2
    + [occipital_color] * 8
)

fc_info = create_info(ch_names=desired_channel_order, sfreq=250, ch_types="eeg")
montage = make_standard_montage("GSN-HydroCel-128")
fc_info.set_montage(montage)


def reorder_channels(FC_matrix, channel_names, new_order):
    # Reorder the channels in the FC matrix according to the new order
    indices = [channel_names.index(ch) for ch in new_order]
    FC_matrix = FC_matrix + FC_matrix.T
    reordered_matrix = FC_matrix[np.ix_(indices, indices)]
    reordered_matrix = np.tril(reordered_matrix, k=-1)
    return reordered_matrix


def plot_FC_matrices_and_graphs_significant_differences_across_metrics(
    FC_results_folder,
    FC_tensor_list,
    FC_metric_list,
    condition,
    percentage=0.01,
    fdr_control=True,
    show=True,
    save=False,
    vmin=0,
    vmax=1,
):
    # each tensor in list has shape (n_subjects, n_channels, n_channels)

    # take the top half of the RdBu_r cmap as new cmap
    cmap = ListedColormap(colormaps["RdBu_r"](np.linspace(0.5, 1, 256)), name="Rd")

    n_channels = FC_tensor_list[0].shape[1]
    n_connections = int(percentage * n_channels * (n_channels - 1) / 2)

    # plot mean of FC matrices

    n_cols = len(FC_metric_list)

    fig = plt.figure(figsize=(11, 4))  #  do not have constrained_layout=True, otherwise ratios have no real effect
    grid = fig.add_gridspec(
        2,
        n_cols + 1,
        width_ratios=[1] * n_cols + [0.05],
        height_ratios=[1, 1],
        hspace=0.1,
        wspace=0.1,
    )
    axes = []
    axes_conn = []
    for i in range(n_cols):
        ax = fig.add_subplot(grid[0, i])
        axes.append(ax)
        ax_conn = fig.add_subplot(grid[1, i])
        axes_conn.append(ax_conn)

    cax = fig.add_subplot(grid[:, -1])

    for ax_idx in range(n_cols):

        title = get_metric_name(FC_metric_list[ax_idx])

        FC_mean = np.mean(FC_tensor_list[ax_idx], axis=0)

        FC_mean_ordered = reorder_channels(
            FC_mean,
            [f"E{idx}" for idx in range(1, 129) if f"E{idx}" in desired_channel_order],
            new_order=desired_channel_order,
        )

        im = plot_matrix_with_separation_lines(axes[ax_idx], FC_mean_ordered, vmin=vmin, vmax=vmax, cmap=cmap)
        axes[ax_idx].set_title(f"{title}")

        plot_connectivity_over_head(
            FC_mean_ordered,
            fc_info,
            axes_conn[ax_idx],
            n_connections,
            node_size=8,
            node_color=fc_node_colors,
            show=False,
            edge_cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    remove_axes_labels_and_make_colored_bars(axes)
    create_legend(fig)
    fig.colorbar(im, cax=cax, location="right")

    if save:
        fig.savefig(
            Path(
                f"{FC_results_folder}",
                "plots",
                f"mean_all_metrics_{condition}_graph_percentage_{percentage}.png",
            ),
            dpi=500,
            bbox_inches="tight",
            pad_inches=0.1,
        )

    fig.suptitle(f"Average of binarized marices across subjects, for each measure")

    if not show:
        plt.close()

    # plot significant differences

    n_cols = int(binom(len(FC_tensor_list), 2))

    fig = plt.figure(figsize=(24, 4))  #  do not have constrained_layout=True, otherwise ratios have no real effect
    grid = fig.add_gridspec(
        2, n_cols + 1, width_ratios=[1] * n_cols + [0.05], height_ratios=[1, 1], hspace=0.2, wspace=0.1
    )
    axes = []
    axes_conn = []
    for i in range(n_cols):
        ax = fig.add_subplot(grid[0, i])
        axes.append(ax)
        ax_conn = fig.add_subplot(grid[1, i])
        axes_conn.append(ax_conn)

    cax = fig.add_subplot(grid[:, -1])

    # check which edges are significantly different: = 1 where p<0.05, else 0
    for ax_idx, (i, j) in enumerate(itertools.combinations(range(len(FC_tensor_list)), 2)):
        stat, p = wilcoxon(FC_tensor_list[i], FC_tensor_list[j], alternative="two-sided")
        if fdr_control:
            p[~np.isnan(p)] = false_discovery_control(
                p[~np.isnan(p)], method="bh"
            )  # multiple tests correction for non nan values
        binary_matrix = np.zeros_like(p)
        binary_matrix[p < 0.05] = 1 - p[p < 0.05]
        print(
            f"{FC_metric_list[i]} vs. {FC_metric_list[j]}: {np.count_nonzero(binary_matrix) / (n_channels * (n_channels - 1) / 2)}"
        )

        # matrix
        binary_matrix_ordered = reorder_channels(
            binary_matrix,
            [f"E{idx}" for idx in range(1, 129) if f"E{idx}" in desired_channel_order],
            new_order=desired_channel_order,
        )
        im = plot_matrix_with_separation_lines(axes[ax_idx], binary_matrix_ordered, vmin=vmin, vmax=vmax, cmap=cmap)
        axes[ax_idx].set_title(f"{get_metric_name(FC_metric_list[i])} vs. {get_metric_name(FC_metric_list[j])}")

        # scalp map

        plot_connectivity_over_head(
            binary_matrix_ordered,
            fc_info,  # or pos2d array
            axes_conn[ax_idx],
            n_connections,
            node_size=8,
            node_color=fc_node_colors,
            show=False,
            edge_cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    remove_axes_labels_and_make_colored_bars(axes)
    create_legend(fig)
    fig.colorbar(im, cax=cax, location="right")

    if save:
        fig.savefig(
            Path(
                f"{FC_results_folder}",
                "plots",
                f"differences_all_metrics_{condition}_graph_percentage_{percentage}.png",
            ),
            dpi=1000,
            bbox_inches="tight",
            pad_inches=0.2,
        )

    fig.suptitle(f"Significant differences across metrics")

    if not show:
        plt.close()


def plot_FC_matrices_and_graphs_difference_and_significant_values(
    FC_results_folder,
    FC_tensor_diff,
    FC_metric,
    percentage=0.01,
    fdr_control=True,
    show=True,
    save=False,
):

    # tensors have shape (n_subjects, n_channels, n_channels)

    # average difference matrix across subjects
    average_difference_matrix = np.mean(FC_tensor_diff, axis=0)
    average_difference_matrix_ordered = reorder_channels(
        average_difference_matrix,
        [f"E{idx}" for idx in range(1, 129) if f"E{idx}" in desired_channel_order],
        new_order=desired_channel_order,
    )

    # check which edges have EC != EO: significantly different edges = 1 where (adjusted) p<0.05, else 0
    stat, p = wilcoxon(FC_tensor_diff, alternative="two-sided")
    if fdr_control:
        p[~np.isnan(p)] = false_discovery_control(
            p[~np.isnan(p)], method="bh"
        )  # multiple tests correction for non nan values
    significant_difference_matrix = np.zeros_like(p)
    significant_difference_matrix[p < 0.05] = 1 - p[p < 0.05]
    significant_difference_matrix_ordered = reorder_channels(
        significant_difference_matrix,
        [f"E{idx}" for idx in range(1, 129) if f"E{idx}" in desired_channel_order],
        new_order=desired_channel_order,
    )

    # plots
    fig = _plot(
        [average_difference_matrix_ordered, significant_difference_matrix_ordered],
        ["Average differences", "Significant differences"],
        FC_metric,
        percentage=percentage,
    )

    if save:
        Path(f"{FC_results_folder}", "plots").mkdir(parents=True, exist_ok=True)
        fig.savefig(
            Path(
                f"{FC_results_folder}",
                "plots",
                f"differences_{FC_metric}_graph_percentage_{percentage}.png",
            ),
            dpi=1000,
            bbox_inches="tight",
            pad_inches=0.1,
        )

    if not show:
        plt.close()


def remove_axes_labels_and_make_colored_bars(axes):
    # remove ticks

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    # make colored bars next to axes

    channel_to_color = {}
    for region, info in tick_colors.items():
        for ch in info["ticks"]:
            channel_to_color[ch] = info["color"]
    color_list = [channel_to_color[ch] for ch in desired_channel_order]
    rgba = np.array([to_rgba(x) for x in color_list])

    for ax in axes:
        divider = make_axes_locatable(ax)
        ax_left = divider.append_axes("left", size="5%", pad=0.05)
        ax_bottom = divider.append_axes("bottom", size="5%", pad=0.05)

        ax_left.imshow(rgba[:, None, :], aspect="auto")
        ax_left.set_xticks([])
        ax_left.set_yticks([])

        ax_bottom.imshow(rgba[None, :, :], aspect="auto")
        ax_bottom.set_xticks([])
        ax_bottom.set_yticks([])


def _plot(FC_matrix_plot_list, title_list, FC_metric, percentage=0.01):

    # define vmin and vmax for the colorbar based on the FC metric
    vmin = np.zeros(2)
    vmax = np.zeros(2)
    if FC_metric == "imcoh":
        vmin[0] = -0.5
        vmax[0] = 0.5
    elif FC_metric == "absimcoh":
        vmin[0] = -0.1
        vmax[0] = 0.1
    else:
        vmin[0] = -0.3
        vmax[0] = 0.3

    # for significance plot. vmin and vmax are 0 and 1
    vmin[1] = 0
    vmax[1] = 1
    n_ticks = [5, 3]

    if FC_metric == "imcoh":
        cmap = "RdBu_r"
    else:
        # take the top half of the RdBu_r cmap as new cmap
        cmap = ["RdBu_r", ListedColormap(colormaps["RdBu_r"](np.linspace(0.5, 1, 256)), name="Rd")]

    n_channels = FC_matrix_plot_list[0].shape[0]
    n_connections = int(percentage * n_channels * (n_channels - 1) / 2)

    fig = plt.figure(figsize=(5.5, 4.2))  #  do not have constrained_layout=True, otherwise ratios have no real effect
    # have an empty axis next to the first colorbar to have space for the ticks
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 0.05, 0.3, 1, 0.05], height_ratios=[1, 1], hspace=0.1, wspace=0.0)

    axes = []
    axes_conn = []
    for i in [0, 3]:
        ax = fig.add_subplot(grid[0, i])
        axes.append(ax)
        ax_conn = fig.add_subplot(grid[1, i])
        axes_conn.append(ax_conn)

    cax = [fig.add_subplot(grid[:2, 1]), fig.add_subplot(grid[:2, 4])]

    for idx, FC_matrix in enumerate(FC_matrix_plot_list):

        # set upper triangular part of the matrix to nan to not fill the values in the plot
        rows, cols = np.triu_indices(FC_matrix.shape[0], k=0)
        FC_matrix[rows, cols] = np.nan

        im = plot_matrix_with_separation_lines(axes[idx], FC_matrix, vmin=vmin[idx], vmax=vmax[idx], cmap=cmap[idx])

        plot_connectivity_over_head(
            FC_matrix,
            fc_info,  # or pos2d array
            axes_conn[idx],
            n_connections,
            node_size=8,
            node_color=fc_node_colors,
            show=False,
            edge_cmap=cmap[idx],
            vmin=vmin[idx],
            vmax=vmax[idx],
        )

        fig.colorbar(im, cax=cax[idx], ticks=np.linspace(vmin[idx], vmax[idx], n_ticks[idx]))

    axes[0].set_title(title_list[0])
    axes[1].set_title(title_list[1])
    remove_axes_labels_and_make_colored_bars(axes)
    # create_legend(fig)

    title = get_metric_name(FC_metric)

    fig.suptitle(title, fontweight="bold", x=0.5, y=1)

    return fig


def plot_connectivity_over_head(
    data,
    pos,
    axes,
    n_keep,
    node_size=20,
    node_color="k",
    edge_cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    show=True,
):

    # code written by GitHub Copilot, using MNE topomap as reference

    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError(f"`data` must be square (n_channels, n_channels), got {data.shape}.")
    n_ch = data.shape[0]

    picks = np.arange(len(pos.ch_names))
    xy = _find_topomap_coords(pos, picks=picks)

    if xy.shape[0] != n_ch:
        raise ValueError(f"Number of positions ({xy.shape[0]}) must match matrix size ({n_ch}).")

    # draw MNE head/nose/ears exactly like topomap
    im, _ = plot_topomap(
        np.zeros(n_ch),
        pos,
        axes=axes,
        show=False,
        sensors=False,
        contours=0,
        outlines="head",
    )
    im.set_alpha(0.0)  # keep only outlines, hide interpolated image

    # Determine strongest edges from lower triangle
    tril = np.tril_indices(n_ch, k=-1)
    weights = data[tril]
    strength = np.abs(weights)

    keep_idx = np.argsort(strength)[::-1][:n_keep] if n_keep > 0 else np.array([], dtype=int)

    rows = tril[0][keep_idx]
    cols = tril[1][keep_idx]
    vals = data[rows, cols] if n_keep > 0 else np.array([])

    cmap = plt.get_cmap(edge_cmap)
    norm = Normalize(vmin=vmin, vmax=vmax)

    # Draw nodes
    if isinstance(node_color, (list, np.ndarray)):
        if len(node_color) != n_ch:
            raise ValueError("`node_color` list/array must have length n_channels.")
        c = node_color
    else:
        c = [node_color] * n_ch
    axes.scatter(xy[:, 0], xy[:, 1], s=node_size, c=c)

    for i, j, w in zip(rows, cols, vals):
        # Now draw edges so they are on top of nodes. If there are no edges to draw, skip this step.
        if w != 0:
            axes.plot(
                [xy[i, 0], xy[j, 0]],
                [xy[i, 1], xy[j, 1]],
                color=cmap(norm(w)),
                linewidth=1.5,
                alpha=0.9,
            )

    if show:
        plt.show()


def plot_matrix_with_separation_lines(ax, matrix, vmin, vmax, cmap):

    n_channels = matrix.shape[0]

    mat = matrix.astype(float).copy()
    upper_idx = np.triu_indices(n_channels, k=1)
    mat[upper_idx] = np.nan

    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)

    # Block divider lines
    boundaries = np.cumsum([0] + [len(group["ticks"]) for group in tick_colors.values()])
    for b in boundaries[1:-1]:
        b_adj = b - 0.5  # imshow pixel offset

        # Horizontal segment: left edge → diagonal
        ax.plot([-0.5, b_adj], [b_adj, b_adj], color="black", linewidth=0.5, clip_on=False)
        # Vertical segment: diagonal → bottom edge
        ax.plot([b_adj, b_adj], [b_adj, n_channels - 0.5], color="black", linewidth=0.5, clip_on=False)

    return im


def create_legend(fig):
    handles = [
        mpatches.Patch(color=region["color"], label=region_name.capitalize())
        for region_name, region in tick_colors.items()
        if region_name != "rest" != "Rest"
    ]

    fig.legend(handles=handles, loc="lower center", ncol=len(tick_colors), frameon=False)
