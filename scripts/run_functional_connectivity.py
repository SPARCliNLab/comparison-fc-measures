from src.preprocessing import ask_path
from src.functional_connectivity import extract_segments, compute_connectivity

import mne
import numpy as np

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------
N_SEGMENTS = 4

FREQ = 9

# ----------------------------------------------------------------------------
input_path = ask_path("Path to the input data: ", must_exist=True)
suffix = '_preprocessed.fif'

output_path = ask_path("Path to save the output: ")
output_path.parent.mkdir(parents=True, exist_ok=True)
print(f"Reading from {input_path}, writing to {output_path}")

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
for eeg_file in sorted(input_path.glob(f"*{suffix}")):

    file_name = eeg_file.name.removesuffix(suffix)
    output_file = output_path / f"{file_name}_FCresults.npy"    # Optional: change name and/or extension

    if output_file.exists():
        print(f"Skipping {file_name}: output already exists")
        continue

    print(f"Processing {file_name}...")

    # Load data
    eeg = mne.io.read_raw_fif(file_name, preload=True)

    # Extract fixed-length segments
    segments_per_condition = extract_segments(eeg, conditions={'EO': 'eyes open', 'EC': 'eyes closed'}, time_window=(0, 15), picks=None)

    # Same number of segments for both conditions
    if min(len(segments_per_condition['EO']), len(segments_per_condition['EC'])) < N_SEGMENTS:
        print(f'Skipping {file_name}, not enough segments')
        continue

    segments_per_condition = {task: arr[:N_SEGMENTS] for task, arr in segments_per_condition.items()}

    fc_results = compute_connectivity(eeg, segments_per_condition, FREQ, conn_modes=['segment', 'concat'], tfr_parameters=[1, 5], conn_measures=['coh', 'cohy', 'plv', 'pli', 'wpli'])

    # --- Save results ---
    np.save(output_file, fc_results)
