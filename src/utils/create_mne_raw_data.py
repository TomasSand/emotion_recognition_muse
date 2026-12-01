import mne
import numpy as np
import pandas as pd


def create_raw(EEG, sfreq):
    EEG = EEG.T
    eeg = EEG * 1e-6
    ch_names = ['AF3', 'TP9', 'TP10', 'AF4']
    ch_types = ['eeg'] * len(ch_names)
    info = mne.create_info(ch_names, ch_types=ch_types, sfreq=sfreq)
    raw = mne.io.RawArray(eeg, info)
    raw.set_montage('standard_1020')

    # raw.plot(block=True)
    return raw.copy()


def create_raw_to_fixed_epochs(eeg, sfreq):
    ch_names = ['AF3', 'TP9', 'TP10', 'AF4']
    ch_types = ['eeg'] * len(ch_names)
    info = mne.create_info(ch_names, ch_types=ch_types, sfreq=sfreq)
    raw = mne.io.RawArray(eeg, info)
    raw.set_montage('standard_1020')

    # raw.plot(block=True)
    return raw.copy()


def create_aligned_timestamps_marker(eeg, eeg_timestamps, marker):
    eeg_values = eeg_timestamps['timestamps'].astype(float).values
    marker_values = marker['timestamps'].astype(float).values

    idx_closest = np.abs(eeg_values[:, None] - marker_values[None, :]).argmin(axis=0)

    n_eeg = len(eeg_values)
    marker_desc_aligned = np.full(n_eeg, np.nan, dtype=object)
    marker_desc_aligned[idx_closest] = marker['marker'].values
    marker_desc_aligned = pd.DataFrame(marker_desc_aligned)

    df_aligned = pd.concat([eeg, marker_desc_aligned], axis=1).reset_index(drop=True)
    df_aligned.replace(to_replace=np.nan, value=0, inplace=True)

    return df_aligned


def create_raw_marker(eeg):
    eeg_data = eeg[['AF3', 'TP9', 'TP10', 'AF4']]
    marker_channels = eeg[0]

    data = eeg_data * 1e-6

    sfreq = 256
    ch_names = list(eeg_data.columns)
    ch_types = ['eeg'] * 4

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data.T, info)

    event_mask = np.where(marker_channels != 0)[0]
    onsets = event_mask / sfreq
    descriptions = marker_channels.loc[event_mask].astype(str).values
    durations = np.zeros(len(onsets)) + 0.01

    # Crea annotazioni
    annotations = mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    raw.set_annotations(annotations)
    raw.set_montage('standard_1020')

    return raw.copy()
