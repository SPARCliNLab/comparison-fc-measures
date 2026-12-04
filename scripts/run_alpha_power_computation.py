import mne
import numpy as np

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import frequency_for_recording, input_files, subject_frequencies
from src.functional_connectivity import extract_segments
from src.alpha_power_computation import compute_ialpha_power_per_channel_and_channel_pair


def run(config):
    suffix = "_preprocessed.fif"
    eeg_files = input_files(config.preprocessed_path, f"*{suffix}")
    frequencies = subject_frequencies(config)
    config.alpha_power_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.preprocessed_path}, writing to {config.alpha_power_path}")

    for eeg_file in eeg_files:
        subject_name = eeg_file.name.removesuffix(suffix)
        output_file_power = config.alpha_power_path / f"{subject_name}_ialpha_power.npy"
        output_file_power_matrix = config.alpha_power_path / f"{subject_name}_ialpha_power_matrix.npy"

        if output_file_power.exists() and output_file_power_matrix.exists():
            print(f"Skipping {subject_name}: output already exists")
            continue

        frequency = frequency_for_recording(frequencies, subject_name, config)

        print(f"Processing {subject_name} with age-dependent APF of {frequency} Hz...")

        # Load preprocessed data
        eeg = mne.io.read_raw_fif(eeg_file, preload=True)
        segments = extract_segments(eeg, config.conditions, config.time_window, picks=None)

        # Same number of segments for both conditions
        if not segments or any(len(segments[condition]) < config.n_segments for condition in config.conditions):
            print(f"Skipping {subject_name}, not enough segments")
            continue
        segments = {task: arr[:config.n_segments] for task, arr in segments.items()}

        # Compute power at the age-depndent APF
        power, matrix = compute_ialpha_power_per_channel_and_channel_pair(
            eeg, segments, frequency, config.conn_modes, config.tfr_parameters
        )
        np.save(output_file_power, power)
        np.save(output_file_power_matrix, matrix)


if __name__ == "__main__":
    run(PipelineConfig())
