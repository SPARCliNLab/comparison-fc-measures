import mne
from mne.time_frequency import dpss_windows, tfr_array_multitaper, EpochsTFRArray
from mne_connectivity import spectral_connectivity_time

import numpy as np

def identify_periods(eeg):

    '''
    Identify eyes open and closed periods from EEG annoations.

    Parameters
    ----------
    eeg : mne.io.Raw
        EEG object with annotations containing 'eyes open'/'eyes closed' labels.

    Returns
    -------
    tuple[list, list]
        Two list of (onset, offset) tuples for open and closed periods.

    Raises
    ------
    ValueError
        If no relevant annotations are found.
    '''

    starts = eeg.annotations.onset - eeg.first_time
    labels = [label.lower() for label in eeg.annotations.description]
    offsets = [*starts[1:], eeg.times[-1]]

    label_to_periods = {'eyes open': [], 'eyes closed': []}

    for onset, offset, label in zip(starts, offsets, labels):
        for key in label_to_periods:
            if key in label:
                label_to_periods[key].append((onset, offset))
                break
    
    open_periods = label_to_periods['eyes open']
    closed_periods = label_to_periods['eyes closed']

    if not open_periods and not closed_periods:
        raise ValueError('No eyes open or eyes closed periods found in annotations')
        
    return open_periods, closed_periods

def extract_segments(eeg, open_periods, closed_periods):

    '''
    Extract EEG data segments for eyes open and closed periods.

    Parameters
    ----------
    eeg : mne.io.Raw
        The EEG object to extract data from.
    open_periods : list[tuple[float, float]]
        List of (start, stop) time pairs for eyes open periods.
    closed_periods : list[tuple[float, float]]
        List of (start, stop) time pairs for eyes closed periods.

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray]]
        Two lists of EEG data arrays for open and closed periods respectively.
    '''

    duration = eeg.times[-1]

    def crop_periods(periods):
        return [eeg.copy().crop(tmin=max(0, start), tmax=min(stop, duration)).get_data() for start, stop in periods]

    return crop_periods(open_periods), crop_periods(closed_periods)

def crop_timewindow_segments(eeg, open_segments, closed_segments, time_window):

    '''
    Crop EEG segments to a specified time window.

    Parameters
    ----------
    eeg : mne.io.Raw
        The EEG object.
    open_segments : list[np.ndarray]
        List of EEG data arrays for eyes open periods.
    closed_segments : list[np.ndarray]
        List of EEG data arrays for eyes closed periods.
    time_window : list[float]
        Start and end times in seconds, e.g. [0, 15]

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray]]
        cropped EEG data arrays for open and closed periods respectively.
    '''

    sfreq = eeg.info['sfreq']
    start_sample = int(time_window[0] * sfreq)
    end_sample = int(time_window[1] * sfreq)

    def crop(segments):
        cropped = []
        for i, segment in enumerate(segments):
            if segment.shape[1] < end_sample:
                print(f'Skipping segment {i}: length {segment.shape[1]} < {end_sample} samples')
                continue
            cropped.append(segment[:, start_sample:end_sample])
        return cropped
        
    return crop(open_segments), crop(closed_segments)

def concatenate_segments(segments_list):

    '''
    Concatenate a list of EEG segments (each of shape [n_channels, n_samples]) along the time axis.

    Returns
    -------
    np.ndarray of shape (n_channels, n_total_samples)
    '''

    return np.concatenate(segments_list, axis=-1)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------- FUNCTIONAL CONNECTIVITY MNE ADAPTED -----------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def compute_connectivity_mne_adapted(eeg, eeg_tasks, conn_modes, conn_metrics, freq_bands, tfr_parameters):

    '''
    Compute spectral connectivity using spectral_connectivity_time.

    Parameters
    ----------
    eeg : mne.io.Raw
        The raw EEG object.
    eeg_task : dict
        Keys are the task name (eyes open or eyes closed), values are list of EEG segments (shape: n_channels, n_samples).
    conn_modes: list[str]
        Connectivity modes to compute.
    conn_metrics : list[str]
        Connectivity metrics to compute.
    freq_bands : dict[str, tuple[float, float]]
        Frequency bands as {band_name: (fmin, fmax)}

    Returns
    -------
    results : dict
        Keys are descriptive results names, values are connectivity matrices.
    '''
    
    sfreq = eeg.info['sfreq']
    results = {}

    def _compute_tfr_object(segments, ialpha, sfreq, tfr_parameters):

        #if not isinstance(segments, list):
        #    segments = [segments]

        power, weights = tfr_array_multitaper(
            segments,
            freqs=[ialpha],
            sfreq=sfreq,
            n_cycles=int(ialpha*tfr_parameters[0]),
            time_bandwidth=tfr_parameters[1],
            return_weights=True
        )

        # Average TFR acrosss segments
        X = np.mean(power, axis=0, keepdims=True)
        times = np.arange(X.shape[-1])/sfreq

        return X, times, weights

    def _run_connectivity(data, ialpha, metric, sfreq):
        '''Centralised spectral_connectivity_time call'''
        return spectral_connectivity_time(
            data, 
            freqs=[ialpha], 
            method=metric, 
            sfreq=sfreq,  
            faverage=True
        )

    def _extract_conn_matrix(conn, concat=False):
        '''Squeezed dense connectivity output.'''
        return conn.get_data(output='dense').squeeze()

    for task_name, eeg_task in eeg_tasks.items():
        # --- Segment ---
        if 'segment' in conn_modes:
            for n_segment, segment in enumerate(eeg_task):
                data = segment[np.newaxis, :, :] # (n_epochs=1, n_channels, n_times)

                for band_name, ialpha in freq_bands.items():
                    X, times, weights = _compute_tfr_object(data, ialpha, sfreq, tfr_parameters)
                    tfr_object = EpochsTFRArray(eeg.info, X, times, [ialpha], weights=weights)

                    for metric in conn_metrics:
                        conn = _run_connectivity(tfr_object, ialpha, metric, sfreq)

                        if metric == 'cohy':
                            key_metric = 'absimcoh'
                            conn_matrix = np.abs(np.imag(_extract_conn_matrix(conn)))

                        else:
                            key_metric = metric
                            conn_matrix = _extract_conn_matrix(conn)

                        key = f'{task_name}_segment{n_segment}_{key_metric}_{band_name}'
                        results[key] = conn_matrix

        # --- Average TFR ---
        if 'average' in conn_modes:
            # Stack all segments into a single 3D array: (n_segments, n_channels, n_times)
            segments_array = np.stack(eeg_task, axis=0)

            for band_name, ialpha in freq_bands.items():
                X, times, weights = _compute_tfr_object(segments_array, ialpha, sfreq, tfr_parameters)
                tfr_object = EpochsTFRArray(eeg.info, X, times, [ialpha], weights=weights)

                for metric in conn_metrics:
                    conn = _run_connectivity(tfr_object, ialpha, metric, sfreq)

                    if metric == 'cohy':
                        key_metric = 'absimcoh'
                        conn_matrix = np.abs(np.imag(_extract_conn_matrix(conn)))

                    else:
                        key_metric = metric
                        conn_matrix = _extract_conn_matrix(conn)

                    key = f'{task_name}_averaged_{key_metric}_{band_name}'
                    results[key] = conn_matrix

        # --- Concat TFR ---
        if 'concat' in conn_modes:
            # Concatenate the TFRs along the time dimension (axis=-1)
            tfr_objects = {band: [] for band in freq_bands}
            meta = {} # times and weights of the first segment

            for n_segment, segment in enumerate(eeg_task):
                data = segment[np.newaxis, :, :] # (n_epochs=1, n_channels, n_times)

                for band_name, ialpha in freq_bands.items():
                    X, times, weights = _compute_tfr_object(data, ialpha, sfreq, tfr_parameters) # (n_epochs=1, n_channels, n_fres, n_times)
                    tfr_objects[band_name].append(X)
                    if n_segment == 0:
                        meta[band_name] = (times, weights)

            for band_name, ialpha in freq_bands.items():
                X_all = np.concatenate(tfr_objects[band_name], axis=-1)
                times_0, weights = meta[band_name]

                # Rebuild a continuous time axis
                tstep = times_0[1] - times_0[0]
                times_all = times_0[0] + np.arange(X_all.shape[-1]) * tstep
                tfr_concat = EpochsTFRArray(eeg.info, X_all, times_all, [ialpha], weights=weights)

                for metric in conn_metrics:
                    conn = _run_connectivity(tfr_concat, ialpha, metric, sfreq)

                    if metric == 'cohy':
                        key_metric = 'absimcoh'
                        conn_matrix = np.abs(np.imag(_extract_conn_matrix(conn)))

                    else:
                        key_metric = metric
                        conn_matrix = _extract_conn_matrix(conn)

                    key = f'{task_name}_concat_{key_metric}_{band_name}'
                    results[key] = conn_matrix
    
    return results