#%%
from pathlib import Path
import pandas as pd
import mne
import numpy as np

from sensorconn_noavg_functions_iapf import identify_periods, extract_segments, crop_timewindow_segments, compute_connectivity_mne_adapted

# %% ARGUMENTS

# 1. Crop the segments to a specific duration (e.g. to first 15 seconds: timewindow = [0, 15])
timewindow = [0, 15]

# 2. Chose to compute connectivity by segment, averaged segments, or both
# Options: segment, average, or ['segment', 'average']
compute_conn = ['segment', 'concat']

# 3. Connectivity metrics (from MNE)
conn_metrics = ['coh', 'cohy', 'plv', 'pli', 'wpli']

# 4. Frequency bands
file_path = Path('Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/26-05-24_iapf_and_delay.xlsx')
subject_col = 'Subject ID'
iapf_col = 'iapf'

data_file = pd.read_excel(file_path, usecols=[subject_col, iapf_col])

allsubjs_iap = {
    row[subject_col]: {'ialpha': row[iapf_col]} for _, row in data_file.iterrows()
}

# 5. Time-Frequency Representation parameters (n_cycles=ialpha*windowlength, time_bandwidth=2*alpha)
# To define: [windowlength, time_bandwidth]
tfr_parameters = [1, 5]

# %% FIXED VARIABLES

# Channel order based on the brain regions from the manufacturer
ch_order = ['E21', 'E25', 'E22', 'E32', 'E26', 'E18', 'E23', 'E27', 'E19', 'E33', 'E24', # Left frontal
          'E15', 'E16', 'E11', # Shared by left and right frontal
          'E14', 'E8', 'E9', 'E1', 'E2', 'E10', 'E3', 'E4', 'E123', 'E122', 'E124', # Right frontal
          'E12', 'E28', 'E20', 'E13', 'E29', 'E35', 'E7', 'E30', 'E36', 'E41', 'E31', 'E37', 'E42', 'E47', 'E54', 'E53', # Left central
          'E6', 'E55', # Shared by left and right central
          'E5', 'E118', 'E117', 'E112', 'E111', 'E110', 'E106', 'E105', 'E104', 'E103', 'E80', 'E87', 'E93', 'E98', 'E79', 'E86', # Right central
          'E38', 'E43', 'E34', 'E44', 'E39', 'E40', 'E49', 'E45', 'E46', 'E50', 'E56', 'E57', 'E63', # Left temporal
          'E121', 'E120', 'E116', 'E114', 'E115', 'E109', 'E113', 'E108', 'E102', 'E101', 'E107', 'E100', 'E99', # Right temporal
          'E51', 'E52', 'E61', 'E60', 'E58', 'E59', # Left parietal 
          'E62', # Shared by left and right parietal
          'E97', 'E92', 'E78', 'E85', 'E96', 'E91', # Right parietal
          'E67', 'E66', 'E71', 'E64', 'E65', 'E70', 'E69', 'E74', # Left occipital
          'E72', 'E75', # Shared by left and right occipital
          'E77', 'E84', 'E76', 'E90', 'E95', 'E83', 'E89', 'E82', # Right occipital
          'E17', 'E128', 'E125', 'E48', 'E119', 'E68', 'E73', 'E81', 'E88', 'E94',
          'E126', 'E127']

# %% CONFIGURATION
eeg_folder = Path('Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/Cropped_Preprocessed+shift_EEGs/29-10-2026_Ilses-adaptedpreprocessing')
eeg_sufix = '_preprocessed.fif'

output_dir = Path('Z:/Code/Codes_SPARCliN/neuromark/05_SuperSEN_copy/FC_results/freqs_ialpha_peak/FC_30-10-26/data')

# MAIN ANALYSIS
subjects_id = data_file[subject_col].values

for subject_id in subjects_id:

    # --- Avoid recomputing existing results ---
    file_name = f'{subject_id}_FCresults.npy'
    file_path = output_dir / file_name

    if file_path.exists():
        print(f'Skipping {subject_id}, file already exists.')
        continue

    print(f'Processing subject: {subject_id}')

    # --- Load and preprocess EEG ---
    eeg_path = eeg_folder / f'{subject_id}{eeg_sufix}'
    eeg = mne.io.read_raw_fif(eeg_path, preload=True)
    eeg.set_eeg_reference(projection=True)
    eeg.reorder_channels(ch_order)

    # --- Identify eyes open and eyes closed periods ---
    EO_periods, EC_periods = identify_periods(eeg)

    # --- Extract eyes open and eyes closed segments ---
    eeg_EO, eeg_EC = extract_segments(eeg, EO_periods, EC_periods)

    # --- Crop segments to fixed time window ---
    eeg_EO_cropped, eeg_EC_cropped = crop_timewindow_segments(eeg, eeg_EO, eeg_EC, timewindow)

    # --- Subject-specific individual alpha peak ---
    freq_bands = allsubjs_iap[subject_id]

    # --- Connectivity ---
    eeg_tasks = {
        'EO': eeg_EO_cropped,
        'EC': eeg_EC_cropped
    }

    # Take the same number of segments
    n_segments = min(len(eeg_tasks['EO']), len(eeg_tasks['EC']), 4)
    if n_segments < 4:
        print(f'Skipping {subject_id}, not enough segments')
        continue

    for task in ('EO', 'EC'):
        eeg_tasks[task] = eeg_tasks[task][:n_segments]

    fc_results = compute_connectivity_mne_adapted(eeg, eeg_tasks, compute_conn, conn_metrics, freq_bands, tfr_parameters)

    # --- Save results ---
    np.save(file_path, fc_results)
