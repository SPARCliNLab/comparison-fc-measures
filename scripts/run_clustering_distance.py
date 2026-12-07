import numpy as np
import pandas as pd

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import input_files
from src.clustering_distance import get_electrodes_distance, get_ami_per_measure


def run(config):
    suffix = "_FCresults.npy"
    fc_files = input_files(config.fc_path, f"*{suffix}")
    output_path = config.results_path / "clustering_distance"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.fc_path}, writing to {output_path}")
    data_types = [f"segment{x}" for x in range(config.n_segments)]
    dist_matrix = get_electrodes_distance(config.montage, exclude=config.channels_to_remove)
    if dist_matrix.shape[0] < config.n_channels:
        raise ValueError(f"Distance montage has fewer than {config.n_channels} channels after exclusions")
    # dist_matrix = dist_matrix[:config.n_channels, :config.n_channels]  # TODO: one should be able to remove this without changingr results
    rows = []
    for data_file in fc_files:
        subject_id = data_file.name.removesuffix(suffix)
        print(f"Processing subject: {subject_id}")
        data = np.load(data_file, allow_pickle=True).item()
        ami_results = get_ami_per_measure(
            data, subject_id, config.conn_measures, list(config.conditions), data_types,
            slice(0, config.n_channels), dist_matrix, config.distance_threshold,
        )
        rows.append({"Subject ID": subject_id, **ami_results})
    pd.DataFrame(rows).to_excel(
        output_path / f"ami_results_distance-pruning_{config.distance_threshold}%-removed.xlsx", index=False
    )
    print(f"Analysis completed. Results saved to: {output_path}")


if __name__ == "__main__":
    run(PipelineConfig())
