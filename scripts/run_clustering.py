import numpy as np
import pandas as pd

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import input_files
from src.clustering import get_ami_per_measure


def run(config):
    suffix = "_FCresults.npy"
    fc_files = input_files(config.fc_path, f"*{suffix}")
    
    output_path = config.results_path / "clustering"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.fc_path}, writing to {output_path}")
    data_types = [f"segment{x}" for x in range(config.n_segments)]
    rows = []
    for data_file in fc_files:
        subject_id = data_file.name.removesuffix(suffix)
        print(f"Processing subject: {subject_id}")
        data = np.load(data_file, allow_pickle=True).item()
        ami_results = get_ami_per_measure(
            data, subject_id, config.conn_measures, list(config.conditions), data_types,
            channel_idx=slice(0, config.n_channels),
        )
        rows.append({"Subject ID": subject_id, **ami_results})
    pd.DataFrame(rows).to_excel(output_path / "ami_results.xlsx", index=False)
    print(f"Analysis completed. Results saved to: {output_path}")


if __name__ == "__main__":
    run(PipelineConfig())
