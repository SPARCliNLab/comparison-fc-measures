from pathlib import Path

import numpy as np
import pyprep

import mne

def ask_path(prompt, must_exist=False):
    while True:
        path = Path(input(prompt).strip().strip('"'))
        if must_exist and not path.exists():
            print("That path doesn't exist, try again.")
            continue
        return path

def find_bad_channels(eeg):
    nc = pyprep.NoisyChannels(eeg, random_state=42)
    nc.find_all_bads(ransac=True)

    bads = sorted(nc.get_bads())
    eeg.info["bads"] = list(bads)
    return eeg

def reject_artifact_epochs(raw, epoch_dur=1.0, thresh=100e-6, mode="abs", chan_frac=0.75):
    """Drop fixed-length windows whose amplitude exceeds 'thresh', concatenate the surviving windows and remap onset-only annotations.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous data.
    epoch_dur : float
        Window length in seconds.
    thresh : float
        Threshold in volts.
    mode : {"abs", "ptp"}
        How the amplitude of ONE channel in ONE epoch is measured.
        "abs": max |x| within the epoch.
        "ptp": peak-to-peak (max - min) within the epoch (this is what MNE's 'reject=dict(eeg=...)', much stricter criterion.
    chan_frac : float in (0, 1] or None
        Fraction of good EEG channels that must exceed 'thresh' for the epoch to be rejected (>=).
        E.g.: 0.75 -> at least 75 % of the channels.
        None -> a single channel is enough.
        Works the same for "abs" and "ptp".

    """
    sfreq = raw.info["sfreq"]
    n_per = int(round(epoch_dur * sfreq))        # samples per epoch
    n_ep = raw.n_times // n_per                  # complete epochs only (tail is discarded)

    data = raw.get_data()
    eeg = mne.pick_types(raw.info, eeg=True, exclude="bads")
    X = data[eeg, : n_ep * n_per].reshape(len(eeg), n_ep, n_per)

    # ---- Amplitude criterion ----
    if mode == "abs":
        amp = np.abs(X).max(axis=2)
    elif mode == "ptp":
        amp = np.ptp(X, axis=2)
    else:
        raise ValueError("mode must be 'abs' or 'ptp'")

    n_ch = amp.shape[0]
    if chan_frac is None:
        n_needed = 1  # any single channel
    else:
        if not 0 < chan_frac <= 1:
            raise ValueError("chan_frac must be in (0, 1] or None")
        n_needed = max(1, int(np.ceil(chan_frac * n_ch - 1e-9)))

    n_over = (amp > thresh).sum(axis=0)          # channels over threshold, per epoch
    good = n_over < n_needed
    good_idx = np.flatnonzero(good)              # original indices of surviving epochs
    if len(good_idx) == 0:
        print("All epochs were rejected; check the threshold/units.")
        return False, False

    # ---- Concatenate surviving epochs ----
    samples = (good_idx[:, None] * n_per + np.arange(n_per)).ravel()
    new_raw = mne.io.RawArray(data[:, samples], raw.info.copy(), first_samp=0, verbose=False)

    # ---- Remap annotations ----
    ann = raw.annotations
    s = np.round((ann.onset - raw.first_time) * sfreq).astype(int)  # onset in samples
    e = s // n_per                                                  # epoch containing it
    k = np.searchsorted(good_idx, e)             # first surviving epoch at or after e
    kk = np.minimum(k, len(good_idx) - 1)
    own_epoch_ok = good_idx[kk] == e             # True if the annotation's own epoch survived
    valid = (e < n_ep) & (k < len(good_idx))     # False -> nothing left after it

    # k is also the position of that epoch in the concatenated data
    new_s = kk * n_per + np.where(own_epoch_ok, s - e * n_per, 0)

    moved = (valid & ~own_epoch_ok)[valid]
    new_s, desc, dur = new_s[valid], ann.description[valid], ann.duration[valid]

    keep = np.ones(len(new_s), bool)             # collisions are always adjacent (order is preserved)
    keep[:-1] = new_s[:-1] != new_s[1:]

    new_raw.set_annotations(
        mne.Annotations(
            onset=new_s[keep] / sfreq,
            duration=dur[keep],
            description=desc[keep],
            orig_time=new_raw.info["meas_date"],
        )
    )

    report = dict(
        n_epochs=n_ep,
        n_channels_used=n_ch,
        n_channels_needed=n_needed,
        n_rejected=int((~good).sum()),
        pct_rejected=100 * (~good).mean(),
        n_annotations=len(ann),
        n_annotations_moved=int(moved[keep].sum()),
        n_annotations_dropped=int((~valid).sum() + (~keep).sum()),
        bad_epoch_idx=np.flatnonzero(~good).tolist(),
    )
    return new_raw, report
