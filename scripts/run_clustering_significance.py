import numpy as np
import pandas as pd

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import input_files
from src.clustering_significance import main_wilcoxon, create_fraction_binary_masks, get_ami_per_measure


def run(config):
    suffix = "_FCresults.npy"
    fc_files = input_files(config.fc_path, f"*{suffix}")

    output_path = config.results_path / "clustering_significance"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.fc_path}, writing to {output_path}")

    data_types = [f"segment{x}" for x in range(config.n_segments)]
    channel_idx = slice(0, config.n_channels)
    stats = main_wilcoxon(config.fc_path, ["concat"], config.conn_measures, channel_idx, config.significance_alpha)
    masks = create_fraction_binary_masks(stats, "wilcoxon_pvalues_fdr", config.significance_threshold)
    np.save(output_path / "significance_binarymasks.npy", masks)

    rows = []
    for data_file in fc_files:
        subject_id = data_file.name.removesuffix(suffix)
        print(f"Processing subject: {subject_id}")
        data = np.load(data_file, allow_pickle=True).item()
        ami_results = get_ami_per_measure(
            data, subject_id, config.conn_measures, list(config.conditions), data_types,
            channel_idx, masks, binary_masks_type="concat-wise",
        )
        rows.append({"Subject ID": subject_id, **ami_results})
    pd.DataFrame(rows).to_excel(
        output_path / f"ami_results_significance-pruning_{config.significance_threshold * 100:.0f}%-significant.xlsx",
        index=False,
    )
    print(f"Analysis completed. Results saved to: {output_path}")


if __name__ == "__main__":
    run(PipelineConfig())
