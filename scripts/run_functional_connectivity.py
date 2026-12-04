import mne
import numpy as np

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import frequency_for_recording, input_files, subject_frequencies
from src.functional_connectivity import extract_segments, compute_connectivity


def run(config):
    suffix = "_preprocessed.fif"
    eeg_files = input_files(config.preprocessed_path, f"*{suffix}")
    frequencies = subject_frequencies(config)
    config.fc_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.preprocessed_path}, writing to {config.fc_path}")

    for eeg_file in eeg_files:

        subject_name = eeg_file.name.removesuffix(suffix)
        output_file = config.fc_path / f"{subject_name}_FCresults.npy"
        if output_file.exists():
            print(f"Skipping {subject_name}: output already exists")
            continue
        frequency = frequency_for_recording(frequencies, subject_name, config)
        print(f"Processing {subject_name} with age-dependent APF of {frequency} Hz...")

        # Load preprocessed data
        eeg = mne.io.read_raw_fif(eeg_file, preload=True)
        segments = extract_segments(eeg, config.conditions, config.time_window, picks=None)
        if not segments or any(len(segments[condition]) < config.n_segments for condition in config.conditions):
            print(f"Skipping {subject_name}, not enough segments")
            continue
        segments = {task: arr[:config.n_segments] for task, arr in segments.items()}
        fc_results = compute_connectivity(
            eeg, segments, frequency, config.conn_modes, config.tfr_parameters, config.conn_measures
        )
        np.save(output_file, fc_results)


if __name__ == "__main__":
    run(PipelineConfig())
