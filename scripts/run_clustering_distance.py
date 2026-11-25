from src.preprocessing import ask_path
from src.clustering_distance import get_electrodes_distance, get_ami_per_measure

import numpy as np
import pandas as pd

import mne

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------
measures = ['coh', 'plv', 'absimcoh', 'pli', 'wpli']
conditions = ['EO', 'EC']
n_segments = 4
data_types = [f'segment{x}' for x in range(n_segments)]
n_channels = slice(0, 116)

THRESHOLD = 80 # Percentage threshold of spatial connections to remove (0–100 scale)

# ----------------------------------------------------------------------------
# Distances between electrodes
# ----------------------------------------------------------------------------
montage = "GSN-HydroCel-128"
excluded_chs = ['E17', 'E48', 'E68', 'E73', 'E81', 'E88', 'E94', 'E119', 'E125', 'E126', 'E127', 'E128']
dist_matrix = get_electrodes_distance(montage, exclude=excluded_chs)

# ----------------------------------------------------------------------------
input_path = ask_path("Path to the input data: ", must_exist=True)
suffix = '_FCresults.npy'

output_path = ask_path("Path to save the Excel file: ")
output_path.parent.mkdir(parents=True, exist_ok=True)
print(f"Reading from {input_path}, writing to {output_path}")

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
rows = []
for data_file in sorted(input_path.glob(f"*{suffix}")):

    subject_id = data_file.name.removesuffix(suffix)

    print(f"Processing subject: {subject_id}")

    data = np.load(data_file, allow_pickle=True).item()
    ami_results = get_ami_per_measure(data, subject_id, measures, conditions, data_types, n_channels, dist_matrix, THRESHOLD)

    row = {'Subject ID': subject_id, **{f'{measure}': value for measure, value in ami_results.items()}}
    rows.append(row)

# Create excel file
df = pd.DataFrame(rows)
df.to_excel(output_path / f'ami_results_distance-pruning_{THRESHOLD}%-removed.xlsx', index=False)
print(f"\nAnalysis completed. Results saved to: {output_path}")
