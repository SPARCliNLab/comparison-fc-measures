# there must be a better way of importing than this, but the only alternative I know is making the project a Python package and installing it, and maybe that's a bit too much for now

import sys
from pathlib import Path

project_root = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "src").is_dir())
sys.path.insert(0, str(project_root))


from src.preprocessing import ask_path
from src.alpha_power_correction import (
    save_alpha_power_and_fc_for_all_subjects_in_one_file,
    compute_alpha_power_corrected_connectivity,
)

import numpy as np

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------

conditions = {"EO": "eyes open", "EC": "eyes closed"}
band = "ialpha"
conn_measures = ["coh", "absimcoh", "plv", "pli", "wpli"]
conn_modes = ["segment", "concat"]
n_segments = 4
n_channels = 116

# ----------------------------------------------------------------------------
input_path = ask_path("Path to the input data: ", must_exist=True)
suffix = "_FCresults.npy"

output_path = input_path / f"{band}_power_corrected_data"
output_path.mkdir(parents=True, exist_ok=True)
print(f"Reading from {input_path}, writing to {output_path}")

# first, save alpha power and FC for all subjects in one file, as the files will be needed afterwards

segments = []
if "segment" in conn_modes:
    segments.extend([f"segment{i}" for i in range(n_segments)])
if "concat" in conn_modes:
    segments.append("concat")

print("Saving alpha power and FC for all subjects in one file...")
save_alpha_power_and_fc_for_all_subjects_in_one_file(
    input_path, segments, conn_measures, conditions, n_channels, band
)
print("Done...")

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------

subject_ids = [x.name for x in sorted(Path(input_path, "data").glob(f"*{suffix}"))]
n_subjects = len(subject_ids)

corrected_metric_fc_difference = compute_alpha_power_corrected_connectivity(
    input_path, segments, conn_measures, conditions, n_subjects, n_channels, band
)

for s_idx, fc_file in enumerate(subject_ids):

    file_name = fc_file.removesuffix(suffix)
    output_file = output_path / f"{file_name}_FCresults.npy"  # Optional: change name and/or extension

    corrected_subject_fc_dict = {}
    for measure in conn_measures:
        for segment in segments:
            try:
                corrected_subject_fc_dict[f"difference_{segment}_{measure}"] = corrected_metric_fc_difference[measure][
                    segment
                ][s_idx, :, :]
            except KeyError:  # if segment does not exist
                print(f"{file_name} {segment} does not exist")

    np.save(
        output_file,
        corrected_subject_fc_dict,
    )
