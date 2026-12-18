from dataclasses import dataclass, field
from pathlib import Path

import mne


@dataclass
class PipelineConfig:
    """Paths and parameters shared by the processing scripts."""

    # decide which parts of the analysis to run (comment out if analysis is not needed)
    selected_analysis_steps = [
        "preprocessing",
        "functional_connectivity",
        "alpha_power_computation",
        "alpha_power_correction",
        "clustering",
        "clustering_distance",
        "clustering_significance",
    ]

    # paths: "data_path" is the folder in which your "01_raw" folder lies. The remaining paths are relative to "data_path" by default, but can be set to any path.
    data_path: Path = Path(__file__).resolve().parent.parent / "data" / "HBN"
    raw_path: Path | None = None
    preprocessed_path: Path | None = None
    fc_path: Path | None = None
    alpha_power_path: Path | None = None
    corrected_fc_path: Path | None = None
    clustering_results_path: Path | None = None
    participants_file: Path | None = None
    apf_age_file: Path | None = None
    fc_path_second_dataset: Path | None = None  # path to the FC results of the second dataset (e.g., CBL) for replication analysis

    # parameters depending on the data set -> need to be set when different data is used than HBN release 11
    participants_file_name = "participants.tsv"
    participant_id_column: str = "participant_id"
    participant_age_column: str = "age"
    recording_suffix: str = "_task-RestingState_eeg"
    raw_suffix: str = ".set"
    conditions: dict[str, str] = field(default_factory=lambda: {
            "EO": "instructed_toOpenEyes", "EC": "instructed_toCloseEyes"
    })
    time_window: tuple[float, float] = (0, 10)  # start and end of each EO/EC segment
    n_segments: int = 4
    montage: str = "GSN-HydroCel-129"
    channels_to_remove: list[str] = field(default_factory=lambda: [
        "E17", "E128", "E125", "E48", "E119", "E68", "E73", "E81", "E88", "E94", "E126", "E127"
    ])
    n_channels: int = field(init=False)  # will be automatically computed in __post_init__ based on the montage and channels_to_remove

    # parameters for preprocessing
    line_freq: float = 60.0
    hp_freq: float = 1.0
    lp_freq: float = 100.0
    sfreq_new: float = 250
    win_sec: float = 1.0
    thresh_uv: float = 200e-6

    # parameters for functional connectivity and alpha power computation
    apf_age_column: str = "Age in years"  # in lookup table for age-dependent APF (age_dependent_apf.xlsx)
    apf_frequency_column: str = "APF"
    conn_modes: list[str] = field(default_factory=lambda: ["segment", "concat"])
    tfr_parameters: list[float] = field(default_factory=lambda: [1, 5])
    conn_measures: list[str] = field(default_factory=lambda: ["coh", "plv", "absimcoh", "pli", "wpli"])
    band: str = "alpha"

    # parameters for significance plots
    binarization_thresholds: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    binarization_threshold_to_show: float = 0.2
    measure_pairs_to_show: list[tuple[str, str]] = field(default_factory=lambda: [('coh', 'plv'), ('absimcoh', 'wpli'), ('plv', 'absimcoh')])

    # parameters for clustering
    distance_threshold: float = 80
    significance_alpha: float = 0.05
    significance_threshold: float = 0.2

    def __post_init__(self):
        self.data_path = Path(self.data_path).expanduser()
        defaults = {
            "raw_path": self.data_path / "01_raw",
            "preprocessed_path": self.data_path / "02_preprocessed",
            "fc_path": self.data_path / "03_FC",
            "alpha_power_path": self.data_path / "04_alpha_power",
            "corrected_fc_path": self.data_path / "05_alpha_power_corrected_FC",
            "clustering_results_path": self.data_path / "06_clustering_results",
            "participants_file": self.data_path / self.participants_file_name,
            "apf_age_file": self.data_path.parent / "age_dependent_apf.xlsx",
            "fc_path_second_dataset": self.data_path.parent / "CBL" / "03_FC",
        }
        for name, default in defaults.items():
            value = getattr(self, name)
            setattr(self, name, Path(value).expanduser() if value is not None else default)

        montage_channels = set(
            mne.channels.make_standard_montage(self.montage)
            .get_positions()["ch_pos"]
        )
        removed_channels = set(self.channels_to_remove)
        missing = removed_channels - montage_channels
        if missing:
            raise ValueError(
                f"Channels to remove are not in montage {self.montage!r}: "
                f"{sorted(missing)}"
            )

        self.n_channels = len(montage_channels - removed_channels)

