from src.preprocessing import ask_path
from src.clustering import get_ami_per_measure

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------
measures = ['coh', 'plv', 'absimcoh', 'pli', 'wpli']
conditions = ['EO', 'EC']
n_segments = 4
data_types = [f'segment{x}' for x in range(n_segments)]
n_channels = slice(0, 116)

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
    ami_results = get_ami_per_measure(data, subject_id, measures, conditions, data_types, n_channels=n_channels)

    row = {'Subject ID': subject_id, **{f'AMI for {measure}': value for measure, value in ami_results.items()}}
    rows.append(row)

# Create excel file
df = pd.DataFrame(rows)
df.to_excel(output_path / 'ami_results.xlsx', index=False)
print(f"\nAnalysis completed. Results saved to: {output_path}")
