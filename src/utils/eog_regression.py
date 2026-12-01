from mne.preprocessing import EOGRegression


def eog_regression(raw):
    weights = EOGRegression().fit(raw)
    raw_clean = weights.apply(raw, copy=True)

    return raw_clean