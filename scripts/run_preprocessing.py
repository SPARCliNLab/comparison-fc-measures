from src.preprocessing import ask_path, find_bad_channels, reject_artifact_epochs

import pandas as pd

import mne
from mne_icalabel import label_components

# ----------------------------------------------------------------------------
# Parameters to fine-tune
# ----------------------------------------------------------------------------
LINE_FREQ = 60.0
HP_FREQ, LP_FREQ = 1.0, 100.0

SFREQ_NEW = 250

CH_2_REMOVE = ['E17', 'E128', 'E125', 'E48', 'E119', 'E68', 'E73', 'E81', 'E88', 'E94', 'E126', 'E127']

WIN_SEC = 1.0           # detection window length
THRESH_UV = 200e-6      # threshold per channel

# ----------------------------------------------------------------------------
input_path = ask_path("Path to the input data: ", must_exist=True)
suffix = ".set"
reader = mne.io.read_raw_eeglab 
montage = "GSN-HydroCel-129"

output_path = ask_path("Path to save the output: ")
output_path.parent.mkdir(parents=True, exist_ok=True)

print(f"Reading from {input_path}, writing to {output_path}")

# ----------------------------------------------------------------------------
# Per-participant driver
# ----------------------------------------------------------------------------
epochs_reports = {}
for eeg_file in sorted(input_path.glob(f"*{suffix}")):

    file_name = eeg_file.name.removesuffix(suffix)
    output_file = output_path / f"{file_name}_preprocessed.fif"     # Optional: change name and/or extension

    if not eeg_file.exists():
        print(f"Resting state not found for subject {file_name}")
        continue

    if output_file.exists():
        print(f"Preprocessed file already exists for subject {file_name}, continue with next subject")
        continue

    # Start preprocessing
    print(f"Preprocessing subject: {file_name}")
    
    # Step 1. Load data
    raw = reader(eeg_file, preload=True)
    raw.pick("eeg")
    raw.set_montage(montage, on_missing="raise")

    raw.resample(SFREQ_NEW)

    # Step 2. Filter
    raw.notch_filter(freqs=(LINE_FREQ, LINE_FREQ*2), picks="eeg")
    raw.filter(HP_FREQ, LP_FREQ, picks="eeg")

    # Step 3. Exclude neck channels and mark bad channels
    if CH_2_REMOVE:
        raw.drop_channels(CH_2_REMOVE)

    raw = find_bad_channels(raw)

    # Step 4. Average reference
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # Step 5. Run ICA
    raw_ICA = raw.copy()

    ica = mne.preprocessing.ICA(
            n_components=None,
            method="infomax",
            fit_params=dict(extended=True),
            max_iter="auto",
            random_state=42,
        )
    ica.fit(raw_ICA, picks="eeg", reject_by_annotation=True)

    ic_labels = label_components(raw_ICA, ica, method='iclabel')
    labels = ic_labels['labels']
    exclude_idx = [idx for idx, label in enumerate(labels) if label not in ['brain', 'other']]

    eeg_clean = raw.copy()
    ica.apply(eeg_clean, exclude=exclude_idx)

    # Step 6. Epoch into 1s epochs and reject epochs if 10% or more of the remaining channels exceed ±100 µV
    eeg_preprocessed = eeg_clean.copy()
    eeg_preprocessed, report = reject_artifact_epochs(eeg_preprocessed, epoch_dur=WIN_SEC, thresh=THRESH_UV, mode="ptp", chan_frac=0.1)
    
    if not eeg_preprocessed:
        continue

    epochs_reports[file_name] = report
    
    # Step 7. Interpolate bad channels
    eeg_preprocessed.interpolate_bads(reset_bads=True)

    # Step 8. Average reference
    # After bad channels interpolation, the average is no longer exactly zero across channels
    eeg_preprocessed.set_eeg_reference("average", projection=False, verbose=False)
    
    # Step 9. Save preprocessed EEG
    eeg_preprocessed.save(output_file)
    del raw, raw_ICA, eeg_clean, eeg_preprocessed

# Save report on epochs rejection per file
df = pd.DataFrame.from_dict(epochs_reports, orient="index")
df.index.name = "Subject ID"
df.to_excel(output_path / 'Epoch_rejection_report.xlsx')
