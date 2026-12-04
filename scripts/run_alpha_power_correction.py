import numpy as np

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import input_files
from src.alpha_power_correction import (
    save_alpha_power_and_fc_for_all_subjects_in_one_file,
    compute_alpha_power_corrected_connectivity,
)


def run(config):
    
    suffix = "_FCresults.npy"
    fc_files = input_files(config.fc_path, f"*{suffix}")
    if not config.alpha_power_path.is_dir():
        raise FileNotFoundError(f"Alpha-power directory does not exist: {config.alpha_power_path}")
    segments = [f"segment{i}" for i in range(config.n_segments)] if "segment" in config.conn_modes else []
    if "concat" in config.conn_modes:
        segments.append("concat")

    output_path = config.results_path / f"{config.band}_power_corrected_data"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.fc_path} and {config.alpha_power_path}, writing to {output_path}")

    # first, save alpha power and FC for all subjects in one file, as the files will be needed afterwards
    save_alpha_power_and_fc_for_all_subjects_in_one_file(
        config.fc_path, segments, config.conn_measures, config.conditions, config.n_channels, config.band,
        fc_data_path=config.fc_path, alpha_power_path=config.alpha_power_path,
    )

    # compute alpha-power corrected connectivity (needs all subjects data)
    corrected = compute_alpha_power_corrected_connectivity(
        config.fc_path, segments, config.conn_measures, config.conditions, len(fc_files), config.n_channels, config.band,
        alpha_power_path=config.alpha_power_path,
    )
    for s_index, fc_file in enumerate(fc_files):
        subject_name = fc_file.name.removesuffix(suffix)
        corrected_fc_results = {
            f"difference_{segment}_{measure}": corrected[measure][segment][s_index, :, :]
            for measure in config.conn_measures for segment in segments
        }
        np.save(output_path / f"{subject_name}_FCresults.npy", corrected_fc_results)


if __name__ == "__main__":
    run(PipelineConfig())
