import mne
import pandas as pd
from mne_icalabel import label_components

from scripts.pipeline_config import PipelineConfig
from scripts.pipeline_helpers import input_files
from src.preprocessing import find_bad_channels, reject_artifact_epochs


def run(config):
    eeg_folders = input_files(config.raw_path, '*')

    # keep only folders (no files)
    eeg_folders = [f for f in eeg_folders if f.is_dir()]

    output_path = config.preprocessed_path
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Reading from {config.raw_path}, writing to {output_path}")

    epochs_reports = {}
    for eeg_folder in eeg_folders:
        # find the EEG file in the subfolder
        eeg_file = eeg_folder / "eeg" / f"{eeg_folder.name}{config.recording_suffix}{config.raw_suffix}"
        if not eeg_file.exists():
            print(f"Check the path of the EEG file: EEG file not found for subject {eeg_folder.name}")
            continue

        subject_id = eeg_file.name.removesuffix(config.raw_suffix).removesuffix(config.recording_suffix)
        output_file = output_path / f"{subject_id}_preprocessed.fif"
        if output_file.exists():
            print(f"Preprocessed file already exists for subject {subject_id}, continue with next subject")
            continue

        print(f"Preprocessing subject: {subject_id}")

        # Step 1. Load data (some files throw errors when loading)
        try:
            raw = mne.io.read_raw_eeglab(eeg_file, preload=True)
        except Exception as e:
            print(f"Error loading EEG file for subject {subject_id}: {e}")
            continue

        raw.pick("eeg")
        raw.set_montage(config.montage, on_missing="raise")
        raw.resample(config.sfreq_new)

        # Step 2. Filter
        raw.notch_filter(freqs=(config.line_freq, config.line_freq * 2), picks="eeg")
        raw.filter(config.hp_freq, config.lp_freq, picks="eeg")

        # Step 3. Exclude neck channels and mark bad channels
        if config.channels_to_remove:
            raw.drop_channels(config.channels_to_remove)
        raw = find_bad_channels(raw)

        # Step 4. Average reference
        raw.set_eeg_reference("average", projection=False, verbose=False)

        # Step 5. Run ICA
        raw_ica = raw.copy()

        ica = mne.preprocessing.ICA(
            n_components=None, method="infomax", fit_params=dict(extended=True),
            max_iter="auto", random_state=42,
        )
        ica.fit(raw_ica, picks="eeg", reject_by_annotation=True)

        labels = label_components(raw_ica, ica, method="iclabel")["labels"]
        exclude_idx = [idx for idx, label in enumerate(labels) if label not in ["brain", "other"]]
        
        eeg_clean = raw.copy()
        ica.apply(eeg_clean, exclude=exclude_idx)

        # Step 6. Epoch into 1s epochs and reject epochs if 10% or more of the remaining channels exceed ±100 µV
        eeg_preprocessed, report = reject_artifact_epochs(
            eeg_clean.copy(), epoch_dur=config.win_sec, thresh=config.thresh_uv, mode="ptp", chan_frac=0.1
        )
        if not eeg_preprocessed:
            continue

        epochs_reports[subject_id] = report

        # Step 7. Interpolate bad channels
        eeg_preprocessed.interpolate_bads(reset_bads=True)

        # Step 8. Average reference
        # After bad channels interpolation, the average is no longer exactly zero across channels
        eeg_preprocessed.set_eeg_reference("average", projection=False, verbose=False)

        # Step 9. Save preprocessed EEG
        eeg_preprocessed.save(output_file)
    # Save report on epochs rejection per file
    report_path = output_path / "Epoch_rejection_report.xlsx"
    df = pd.DataFrame.from_dict(epochs_reports, orient="index")
    df.index.name = "Subject ID"
    if report_path.exists():
        previous = pd.read_excel(report_path, index_col="Subject ID")
        df = pd.concat([previous.loc[~previous.index.isin(df.index)], df])
    df.to_excel(report_path)


if __name__ == "__main__":
    run(PipelineConfig())
