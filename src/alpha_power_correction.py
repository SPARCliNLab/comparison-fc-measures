import numpy as np
from pathlib import Path
from scipy.linalg import lstsq


def save_alpha_power_and_fc_for_all_subjects_in_one_file(
    FC_results_folder, segments, conn_measures, conditions, n_channels, band,
    fc_data_path=None, alpha_power_path=None,
):
    fc_data_path = Path(fc_data_path) if fc_data_path is not None else Path(FC_results_folder)
    alpha_power_path = Path(alpha_power_path) if alpha_power_path is not None else Path(FC_results_folder.parent, f"{band}_power")
    # now load individual alpha power and FC per channel per subject
    subject_ids = [
        x.name.removesuffix("_FCresults.npy")
        for x in sorted(fc_data_path.glob("*.npy"))
        if x.name.endswith("_FCresults.npy")
    ]

    # once load FC and alpha power dicts for all subjects
    fc_dict = {}
    alpha_power_dict = {}
    alpha_power_matrix_dict = {}
    for subject_id in subject_ids:
        fc_dict[subject_id] = np.load(
            Path(fc_data_path, f"{subject_id}_FCresults.npy"),
            allow_pickle=True,
        ).item()
        alpha_power_dict[subject_id] = np.load(
            Path(
                alpha_power_path,
                f"{subject_id}_{band}_power.npy",
            ),
            allow_pickle=True,
        ).item()
        alpha_power_matrix_dict[subject_id] = np.load(
            Path(
                alpha_power_path,
                f"{subject_id}_{band}_power_matrix.npy",
            ),
            allow_pickle=True,
        ).item()

    # now have one dict per FC measure with data of all subjects
    for measure in conn_measures:
        fc = {
            "EO": {},
            "EC": {},
        }
        for condition in conditions:
            for segment in segments:
                fc[condition][segment] = np.zeros((len(subject_ids), n_channels, n_channels))
                for s_idx, subject_id in enumerate(subject_ids):
                    # load connectivity
                    try:
                        fc[condition][segment][s_idx, :, :] = fc_dict[subject_id][f"{condition}_{segment}_{measure}"]
                    except KeyError:
                        fc[condition][segment][s_idx, :, :] = fc_dict[subject_id][
                            f"{condition}_{segment}_{measure}_{band}"
                        ]

        np.save(
            Path(
                fc_data_path,
                f"{measure}_{band}_for_all_subjects.npy",
            ),
            fc,
        )

    # now save alpha power and alpha power in one dict for all subjects
    alpha_power = {
        "EO": {},
        "EC": {},
    }
    alpha_power_matrix = {
        "EO": {},
        "EC": {},
    }
    for condition in conditions:
        for segment in segments:
            alpha_power[condition][segment] = np.zeros((len(subject_ids), n_channels))
            alpha_power_matrix[condition][segment] = np.zeros((len(subject_ids), n_channels, n_channels))
            for s_idx, subject_id in enumerate(subject_ids):
                # load alpha power
                alpha_power[condition][segment][s_idx, :] = alpha_power_dict[subject_id][f"{condition}_{segment}"]
                alpha_power_matrix[condition][segment][s_idx, :, :] = alpha_power_matrix_dict[subject_id][
                    f"{condition}_{segment}"
                ]

    np.save(
        Path(alpha_power_path, f"{band}_power_for_all_subjects.npy"),
        alpha_power,
    )

    np.save(
        Path(alpha_power_path, f"{band}_power_matrix_for_all_subjects.npy"),
        alpha_power_matrix,
    )


def compute_alpha_power_corrected_connectivity(
    FC_results_folder, segments, conn_measures, conditions, n_subjects,n_channels, band,
    fc_data_path=None, alpha_power_path=None,
):
    fc_data_path = Path(fc_data_path) if fc_data_path is not None else Path(FC_results_folder)
    alpha_power_path = Path(alpha_power_path) if alpha_power_path is not None else Path(FC_results_folder, f"{band}_power")

    # load mean alpha power per channel pair
    alpha_power_matrix = np.load(
        Path(alpha_power_path, f"{band}_power_matrix_for_all_subjects.npy"),
        allow_pickle=True,
    ).item()

    corrected_metric_fc_difference = {}

    for measure in conn_measures:
        print(f"Computing alpha power corrected connectivity for measure: {measure}")

        # load fc per channel pair
        fc_matrix = np.load(
            Path(
                fc_data_path,
                f"{measure}_{band}_for_all_subjects.npy",
            ),
            allow_pickle=True,
        ).item()

        # compute difference FC matrix, and center log alpha power matrix: for each subject, compute log alpha_power - mean(log alpha_power(EO))
        fc_matrix["difference"] = {}
        alpha_power_matrix["EC_centered"] = {}
        alpha_power_matrix["EO_centered"] = {}
        for segment in segments:
            fc_matrix["difference"][segment] = fc_matrix["EC"][segment] - fc_matrix["EO"][segment]

            # mean EO log alpha power across all subjects
            mean_EO_log_alpha_power = np.mean(np.log(alpha_power_matrix["EO"][segment]), axis=0)

            for condition in conditions:
                alpha_power_matrix[f"{condition}_centered"][segment] = (
                    np.log(alpha_power_matrix[condition][segment]) - mean_EO_log_alpha_power
                )
                # overwrite infs by nans
                alpha_power_matrix[f"{condition}_centered"][segment][
                    np.isinf(-alpha_power_matrix[f"{condition}_centered"][segment])
                ] = np.nan

        corrected_fc_difference = {
            segment: np.zeros((n_subjects, n_channels, n_channels)) for segment in segments
        }

        for segment in segments:

            # for each channel pair, regress out alpha power from FC values across subjects
            b_cond = np.zeros((n_channels, n_channels))
            b1_ec = np.zeros((n_channels, n_channels))
            b1_eo = np.zeros((n_channels, n_channels))

            for row_idx in range(n_channels):
                for col_idx in range(row_idx):  # compute only corrected lower triangular matrix

                    # design matrix: one row per subject, one column per model term.
                    # The EO column is -logalpha_eo, so its coefficient is b1_EO itself
                    # (the model has "- b1_EO * (...)").
                    X = np.column_stack(
                        [
                            np.ones(n_subjects),
                            alpha_power_matrix[f"EC_centered"][segment][:, row_idx, col_idx],
                            -alpha_power_matrix[f"EO_centered"][segment][:, row_idx, col_idx],
                        ]
                    )
                    (b_cond[row_idx, col_idx], b1_ec[row_idx, col_idx], b1_eo[row_idx, col_idx]), *_ = lstsq(
                        X, fc_matrix["difference"][segment][:, row_idx, col_idx]
                    )

                    # regress out the linear effect of log alpha power
                    corrected_fc_difference[segment][:, row_idx, col_idx] = (
                        fc_matrix["difference"][segment][:, row_idx, col_idx]
                        - b1_ec[row_idx, col_idx] * alpha_power_matrix["EC_centered"][segment][:, row_idx, col_idx]
                        + b1_eo[row_idx, col_idx] * alpha_power_matrix["EO_centered"][segment][:, row_idx, col_idx]
                    )


        corrected_metric_fc_difference[measure] = corrected_fc_difference

    return corrected_metric_fc_difference
