import mne


def extract_eeg_channels(raw, channels):
    raw = raw.copy().pick_channels(channels)

    return raw
