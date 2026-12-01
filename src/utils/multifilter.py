from pyriemann.examples.SSVEP.helpers.ssvep_helpers import extend_signal
import mne

def multifilter(data, frequencies, freq_band):
    eeg = data.get_data()
    shape = eeg.shape
    if len(shape) > 2:
        n_epochs, n_channels, n_times = eeg.shape
        # Concatenate the epochs along the time axis
        data_concat = eeg.transpose(1, 0, 2).reshape(n_channels, n_epochs * n_times)
        info = data.info
        raw = mne.io.RawArray(data_concat, info)

    annotations = raw.annotations
    annotations_no_orig = mne.Annotations(
        onset=annotations.onset,
        duration=annotations.duration,
        description=annotations.description,
        orig_time=None  # questo è ciò che volevamo modificare
    )
    raw_ext = extend_signal(raw, frequencies, freq_band)
    raw_ext.set_annotations(annotations_no_orig)

    # raw_ext.plot(block=True)

    return raw_ext.copy()