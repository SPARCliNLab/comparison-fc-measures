import numpy as np
from mne.time_frequency import tfr_array_multitaper


def compute_ialpha_power_per_channel_and_channel_pair(eeg, segments_per_condition, freq, conn_modes, tfr_parameters):

    sfreq = eeg.info["sfreq"]

    alpha_power = {}
    alpha_power_matrix = {}

    for condition, segment_per_condition in segments_per_condition.items():

        # --- Segment ---
        if "segment" in conn_modes:
            for n_segment, segment in enumerate(segment_per_condition):
                power = tfr_array_multitaper(
                    [segment],
                    freqs=[freq],
                    sfreq=sfreq,
                    n_cycles=int(freq * tfr_parameters[0]),
                    time_bandwidth=tfr_parameters[1],
                    output="power",
                )

                # Remove first dimension (=1 segment)
                X = power[0, :, :, :]

                # Normalize to be in same range as Welch
                raw_psd = X / sfreq

                # Average across times
                raw_psd = np.mean(raw_psd, axis=-1)

                # Average across frequencies if there are multiple evaluated
                alpha_power_temp = np.mean(raw_psd, axis=1)

                key = f"{condition}_segment{n_segment}"
                alpha_power[key] = alpha_power_temp

                # Save average alpha power per channel pair
                n_channels = alpha_power_temp.shape[0]
                alpha_power_matrix[key] = np.zeros((n_channels, n_channels))
                for row_idx in range(n_channels):
                    for col_idx in range(row_idx):
                        alpha_power_matrix[key][row_idx, col_idx] = (
                            alpha_power_temp[row_idx] + alpha_power_temp[col_idx]
                        ) / 2

        # --- Concat TFR ---
        if "concat" in conn_modes:
            power = tfr_array_multitaper(
                [np.hstack(segment_per_condition)],  # concatenate the segments
                freqs=[freq],
                sfreq=sfreq,
                n_cycles=int(freq * tfr_parameters[0]),
                time_bandwidth=tfr_parameters[1],
                output="power",
            )

            # Remove first dimension (was just necessary for computation)
            X = power[0, :, :, :]

            # Normalize to be in same range as Welch
            raw_psd = X / sfreq

            # Average across times
            raw_psd = np.mean(raw_psd, axis=-1)

            # Average across frequencies if there are multiple evaluated
            alpha_power_temp = np.mean(raw_psd, axis=1)

            key = f"{condition}_concat"
            alpha_power[key] = alpha_power_temp

            # Save average alpha power per channel pair
            n_channels = alpha_power_temp.shape[0]
            alpha_power_matrix[key] = np.zeros((n_channels, n_channels))
            for row_idx in range(n_channels):
                for col_idx in range(row_idx):
                    alpha_power_matrix[key][row_idx, col_idx] = (
                        alpha_power_temp[row_idx] + alpha_power_temp[col_idx]
                    ) / 2

    return alpha_power, alpha_power_matrix
