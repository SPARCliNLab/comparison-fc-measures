import numpy as np
import mne
import pandas as pd
from pathlib import Path

from src.preprocessing import ask_path
from src.functional_connectivity import extract_segments
from src.alpha_power_computation import compute_ialpha_power_per_channel_and_channel_pair

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------

conditions = {"EO": "eyes open", "EC": "eyes closed"}

# length of each segment to use
time_window = (0, 10)
N_SEGMENTS = 4

# file in which iAPF is stored, must have at least two columns: "Subject ID" and "iapf"
file_name = Path("Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/26-05-24_iapf_and_delay.xlsx")

input_path = Path(
    "Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/Cropped_Preprocessed+shift_EEGs/files_21-11-2026"
)  # ask_path("Path to the input data: ", must_exist=True)
suffix = "_preprocessed.fif"

output_path = Path(
    "Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/FC_results/freqs_ialpha_peak/FC_21-11-2026/10s_segments/ialpha_power_test"
)  # ask_path("Path to save the output: ")
output_path.mkdir(parents=True, exist_ok=True)
print(f"Reading from {input_path}, writing to {output_path}")

# ----------------------------------------------------------------------------

data_file = pd.read_excel(file_name)

FREQS = {}
for s_idx, subject_id in enumerate(data_file["Subject ID"]):
    s_idx = data_file.index[data_file["Subject ID"] == subject_id][0]
    FREQS[subject_id] = data_file["iapf"][s_idx]

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
for eeg_file in sorted(input_path.glob(f"*{suffix}")):
    file_name = eeg_file.name.removesuffix(suffix)
    output_file_power = output_path / f"{file_name}_ialpha_power.npy"  # Optional: change name and/or extension
    output_file_power_matrix = output_path / f"{file_name}_ialpha_power_matrix.npy"

    if output_file_power.exists() and output_file_power_matrix.exists():
        print(f"Skipping {file_name}: output already exists")
        continue

    print(f"Processing {file_name}...")

    # Load data
    eeg = mne.io.read_raw_fif(eeg_file, preload=True)

    # Extract fixed-length segments
    segments_per_condition = extract_segments(eeg, conditions, time_window, picks=None)

    # Same number of segments for both conditions
    if min(len(segments_per_condition["EO"]), len(segments_per_condition["EC"])) < N_SEGMENTS:
        print(f"Skipping {file_name}, not enough segments")
        continue

    segments_per_condition = {task: arr[:N_SEGMENTS] for task, arr in segments_per_condition.items()}

    try:
        # Compute alpha power
        alpha_power, alpha_power_matrix = compute_ialpha_power_per_channel_and_channel_pair(
            eeg, segments_per_condition, FREQS[file_name], conn_modes=["segment", "concat"], tfr_parameters=[1, 5]
        )
    except KeyError:
        print(f"No iAPF known for subject {file_name}. Skip to the next subject.")
        continue

    # --- Save results ---
    np.save(
        output_file_power,
        alpha_power,
    )
    np.save(
        output_file_power_matrix,
        alpha_power_matrix,
    )
