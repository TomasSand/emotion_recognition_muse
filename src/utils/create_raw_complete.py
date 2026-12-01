import mne
import numpy as np

def create_raw_complete(EEG, marker, sfreq):
    eeg = EEG * 1e-6
    ch_names = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
    ch_types = ['eeg'] * len(ch_names)
    info = mne.create_info(ch_names, ch_types=ch_types, sfreq=sfreq)
    raw = mne.io.RawArray(eeg, info, verbose=0)
    raw.set_montage('standard_1020')

    marker_series = marker.iloc[:, 0]
    change_indices = marker_series[marker_series != marker_series.shift()].index

    # Calcola onsets in secondi
    onsets = change_indices.to_numpy() / sfreq

    # Descrizioni delle condizioni
    descriptions = marker_series.loc[change_indices].astype(str).values

    # Durate fisse di 0.01 secondi (puoi modificarle se vuoi)
    durations = np.full_like(onsets, 0.01, dtype=float)

    # Crea annotazioni MNE
    annotations = mne.Annotations(onset=onsets, duration=durations, description=descriptions)

    # Applica annotazioni al raw object
    raw.set_annotations(annotations)
    raw.set_montage('standard_1020')

    return raw