import numpy as np
from matplotlib import mlab


def psd(trials, sample_rate):
    '''
    Calculates for each trial the Power Spectral Density (PSD).

    Parameters
    ----------
    trials : 3d-array (channels x samples x trials)
        The EEG signal

    Returns
    -------
    trial_PSD : 3d-array (channels x PSD x trials)
        the PSD for each trial.
    freqs : list of floats
        Yhe frequencies for which the PSD was computed (useful for plotting later)
    '''

    nchannels = trials.shape[0]
    nsamples = trials.shape[1]
    ntrials = trials.shape[2]
    freq = int((trials.shape[1] / 2) + 1)
    trials_PSD = np.zeros((nchannels, freq, ntrials))

    # Iterate over trials and channels
    for trial in range(ntrials):
        for ch in range(nchannels):
            # Calculate the PSD
            (PSD, freqs) = mlab.psd(trials[ch, :, trial], NFFT=int(nsamples), Fs=sample_rate, detrend='linear', scale_by_freq=True)
            trials_PSD[ch, :, trial] = PSD.ravel()

    return trials_PSD, freqs