"""Configure and run selected stages with ``python -m scripts.run_all``."""

from importlib import import_module
from pathlib import Path

from scripts.pipeline_config import PipelineConfig


# Edit the stage list, paths, and parameters for your dataset.
SELECTED_STAGES = [
    "preprocessing",
    "functional_connectivity",
    "alpha_power_computation",
    "alpha_power_correction",
    "clustering",
    "clustering_distance",
    "clustering_significance",
]
CONFIG = PipelineConfig(
    data_path=Path(__file__).resolve().parent.parent / "data",
)

AVAILABLE_STAGES = (
    "preprocessing", "functional_connectivity", "alpha_power_computation",
    "alpha_power_correction", "clustering", "clustering_distance", "clustering_significance",
)


def run(stages, config):
    unknown = [stage for stage in stages if stage not in AVAILABLE_STAGES]
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}. Available stages: {AVAILABLE_STAGES}")
    if len(set(stages)) != len(stages):
        raise ValueError("Each stage can only be selected once")
    if config.n_segments <= 0:
        raise ValueError("n_segments must be positive")
    if not config.conn_modes or set(config.conn_modes) - {"segment", "concat"}:
        raise ValueError("conn_modes must contain 'segment', 'concat', or both")
    if set(config.conditions) != {"EO", "EC"}:
        raise ValueError("conditions must contain exactly the EO and EC keys")
    if any(stage.startswith("clustering") for stage in stages) and "segment" not in config.conn_modes:
        raise ValueError("Clustering requires segment-wise connectivity")
    if "clustering_significance" in stages and "concat" not in config.conn_modes:
        raise ValueError("Significance clustering requires concatenated connectivity")
    for stage in stages:
        print(f"\n=== Running {stage} ===", flush=True)
        import_module(f"scripts.run_{stage}").run(config)


if __name__ == "__main__":
    run(SELECTED_STAGES, CONFIG)
