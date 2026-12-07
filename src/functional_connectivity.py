import numpy as np
import re

from mne.time_frequency import tfr_array_multitaper, EpochsTFRArray
from mne_connectivity import spectral_connectivity_time

import re

def _norm(s):
    return re.sub(r'[\s_\-]+', '', s.lower())

def extract_segments(eeg, conditions, time_window, picks=None):
    '''
    Extract fixed-length segments from EEG annotations.

    Each annotated period is assumed to last until the next annotation (or the end of the recording). 
    The 'time_window' is applied relative to the start of each period.
    Periods too short to contain the full window are skipped.

    Parameters
    ----------
    eeg : mne.io.Raw
        EEG object with annotations.
    conditions: dict[str, str]
        Substring searched for in the lower-cased annotation text, e.g. {'open': 'eyes open', 'closed': 'eyes closed'}.
    time_window : tuple[float, float]
        Start and end (seconds) relative to the start of each period, e.g. (0, 15).
    picks : str | list | slice | None
        Channels to extract (anything accepted by 'Raw.get_data'). None = all.

    Returns
    -------
    dict[str, np.ndarray]
        {'open': array, 'closed': array}, each of shape (n_segments, n_channels, n_samples).
        Empty (0, n_channels, n_samples) if no valid segment exists for that condition.
    '''
    sfreq = eeg.info['sfreq']
    n_times = eeg.n_times

    win_start = int(round(time_window[0] * sfreq))
    win_stop = int(round(time_window[1] * sfreq))
    if win_start < 0 or win_stop <= win_start:
        raise ValueError(f'Invalid time_window {tuple(time_window)}')

    onsets = np.round((eeg.annotations.onset - eeg.first_time) * sfreq).astype(int)
    onsets = np.clip(onsets, 0, n_times)
    offsets = np.append(onsets[1:], n_times)

    windows = {name: [] for name in conditions}
    n_periods = 0

    tol = int(round(0.05 * sfreq))  # allow up to 50 ms of annotation jitter

    for onset, offset, desc in zip(onsets, offsets, eeg.annotations.description):
        desc = _norm(desc)
        for name, key in conditions.items():
            if _norm(key) not in desc:
                continue
            n_periods += 1
            start, stop = int(onset) + win_start, int(onset) + win_stop
            deficit = stop - offset

            if deficit > tol:
                print(f"Skipping '{desc}' at {onset / sfreq:.1f}s: period is {(offset - onset) / sfreq:.3f}s, window needs {win_stop - win_start / sfreq:.3f}s")
            else:
                if deficit > 0:
                    # Shift the window earlier so it stays inside the period and keeps the exact length (arr shape must not change).
                    start, stop = start - deficit, stop - deficit
                windows[name].append((start, stop))
            break

    if n_periods == 0:
        print(f"No {', '.join(conditions.values())} periods found in annotations.")
        print('Skipping subject')
        return False

    n_ch = eeg.get_data(picks=picks, start=0, stop=1).shape[0]
    out = {}
    for name, wins in windows.items():
        arr = np.empty((len(wins), n_ch, win_stop - win_start))
        for i, (start, stop) in enumerate(wins):
            arr[i] = eeg.get_data(picks=picks, start=start, stop=stop)
        out[name] = arr

    return out

def _compute_tfr_object(segments, freq, sfreq, tfr_parameters):
    
    power, weights = tfr_array_multitaper(
        segments,
        freqs=[freq],
        sfreq=sfreq,
        n_cycles=int(freq*tfr_parameters[0]),
        time_bandwidth=tfr_parameters[1],
        return_weights=True,
        )

        # Average TFR acrosss segments
    X = np.mean(power, axis=0, keepdims=True)
    times = np.arange(X.shape[-1])/sfreq
    return X, times, weights

def _run_connectivity(data, ialpha, measure, sfreq):

    return spectral_connectivity_time(
            data, 
            freqs=[ialpha], 
            method=measure, 
            sfreq=sfreq,  
            faverage=True
    )

def _extract_conn_matrix(conn):
    return conn.get_data(output='dense').squeeze()

def compute_connectivity(eeg, segments_per_condition, freq, conn_modes, tfr_parameters, conn_measures):
    '''
    Compute spectral connectivity using spectral_connectivity_time.

    Parameters
    ----------
    eeg : mne.io.Raw
        The raw EEG object.
    segments_per_conditon : dict[str, np.ndarray]
        {'open': array, 'closed': array}, each of shape (n_segments, n_channels, n_samples).
    freq: float (or int)
        Frequency in Hz used to compute the connectivity.
    conn_modes: list[str]
        Connectivity modes to compute. Options: segment-wise, concatenated TFRs, or both. E.g. ['segment', 'concat'].
    tfr_parameters : list [str]
        Time-Frequency Representation parameters: windowlength and time_bandwidth.
        From MNE, n_cycles=frequency*windowlength, time_bandwidth=2*alpha.
    conn_measures : list[str]
        Connectivity measures to compute.
        Accepted values are those supported by the mode parameter of spectral_connectivity_time.

    Returns
    -------
    results : dict[str, np.ndarray]
        Keys are descriptive results names, values are connectivity matrices.
    '''
    sfreq = eeg.info['sfreq']
    results = {}

    for condition, segment_per_condition in segments_per_condition.items():
        
        # --- Segment ---
        if 'segment' in conn_modes:
            for n_segment, segment in enumerate(segment_per_condition):
                data = segment[np.newaxis, :, :]                                            # (n_epochs=1, n_channels, n_times)

                X, times, weights = _compute_tfr_object(data, freq, sfreq, tfr_parameters)
                tfr_object = EpochsTFRArray(eeg.info, X, times, [freq], weights=weights)    # (n_epochs=1, n_channels, n_freqs, n_times)

                for measure in conn_measures:

                    if measure == 'absimcoh':
                        conn = _run_connectivity(tfr_object, freq, 'cohy', sfreq)
                        conn_matrix = np.abs(np.imag(_extract_conn_matrix(conn)))

                    else:
                        conn = _run_connectivity(tfr_object, freq, measure, sfreq)
                        conn_matrix = _extract_conn_matrix(conn)

                    key = f'{condition}_segment{n_segment}_{measure}'
                    results[key] = conn_matrix

        # --- Concat TFR ---
        if 'concat' in conn_modes:
            # Concatenate the TFRs along the time dimension (axis=-1)
            tfr_list = []
            times_0, weights = None, None # times and weights of the first segment

            for n_segment, segment in enumerate(segment_per_condition):
                data = segment[np.newaxis, :, :]
                
                X, times, weights_seg = _compute_tfr_object(data, freq, sfreq, tfr_parameters)
                tfr_list.append(X)
                
                if n_segment == 0:
                    times_0, weights = times, weights_seg

            X_all = np.concatenate(tfr_list, axis=-1)

            # Rebuild a continuous time axis
            tstep = times_0[1] - times_0[0]
            times_all = times_0[0] + np.arange(X_all.shape[-1]) * tstep
            
            tfr_concat = EpochsTFRArray(eeg.info, X_all, times_all, [freq], weights=weights)

            for measure in conn_measures:

                if measure == 'absimcoh':                    
                    conn = _run_connectivity(tfr_concat, freq, 'cohy', sfreq)
                    conn_matrix = np.abs(np.imag(_extract_conn_matrix(conn)))
                
                else:
                    conn = _run_connectivity(tfr_concat, freq, measure, sfreq)
                    conn_matrix = _extract_conn_matrix(conn)

                key = f'{condition}_concat_{measure}'
                results[key] = conn_matrix
    
    return results