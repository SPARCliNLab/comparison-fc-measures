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
montage = mne.channels.make_standard_montage("GSN-HydroCel-129")
dist_matrix = get_electrodes_distance(montage)

# ----------------------------------------------------------------------------
input_path = ask_path("Path to the input data: ", must_exist=True)
suffix = '_FCresults.npy'

output_path = ask_path("Path to save the Excel file: ")
output_path.parent.mkdir(parents=True, exist_ok=True)
print(f"Reading from {input_path}, writing to {output_path}")

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
df = pd.DataFrame()
for data_file in sorted(input_path.glob(f"*{suffix}")):

    subject_id = data_file.name.removesuffix(suffix)

    print(f"Processing subject: {subject_id}")

    data = np.load(data_file, allow_pickle=False).item()
    ami_results = get_ami_per_measure(data, subject_id, measures, conditions, data_types, n_channels, dist_matrix, THRESHOLD)

    row = {'Subject ID': subject_id, **{f'AMI for {measure}': value for measure, value in ami_results.items()}}
    df.loc[len(df)] = row

df.to_excel(output_path / 'distance_ami_results.xlsx', index=False)
print(f"\nAnalysis completed. Results saved to: {output_path}")
