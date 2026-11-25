from src.preprocessing import ask_path
from src.clustering_significance import main_wilcoxon, create_fraction_binary_masks, get_ami_per_measure

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------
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
# Significance mask for each measure
# ----------------------------------------------------------------------------
data_types_wilcoxon = ['concat']
alpha = 0.05
stats_results = main_wilcoxon(input_path, data_types_wilcoxon, measures, n_channels, alpha)

stats_key = 'wilcoxon_pvalues_fdr'
THRESHOLD = 0.2 # Percentage threshold of significant connections (0–1 scale)
masks_fraction = create_fraction_binary_masks(stats_results, stats_key, THRESHOLD)
np.save(output_path / "significance_binarymasks.npy", masks_fraction) # save for plot

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
rows = []
for data_file in sorted(input_path.glob(f"*{suffix}")):

    subject_id = data_file.name.removesuffix(suffix)

    print(f"Processing subject: {subject_id}")

    data = np.load(data_file, allow_pickle=True).item()
    ami_results = get_ami_per_measure(data, subject_id, measures, conditions, data_types, n_channels, masks_fraction, binary_masks_type='concat-wise')

    row = {'Subject ID': subject_id, **{f'{measure}': value for measure, value in ami_results.items()}}
    rows.append(row)

# Create excel file
df = pd.DataFrame(rows)
df.to_excel(output_path / f'ami_results_significance-pruning_{THRESHOLD*100:.0f}%-significant.xlsx', index=False)
print(f"\nAnalysis completed. Results saved to: {output_path}")
