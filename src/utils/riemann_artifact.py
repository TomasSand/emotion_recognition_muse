from mne.io import RawArray
from pyriemann.spatialfilters import AJDC
import numpy as np
import matplotlib.pyplot as plt

def remove_artifact_riemann(raw, sfreq):
    info = raw.info
    signal_raw = raw.get_data(units='uV')
    window, overlap = sfreq, 0.5
    fmin, fmax = 1, 45
    ajdc = AJDC(window=window, overlap=overlap, fmin=fmin, fmax=fmax, fs=sfreq,
                dim_red={"max_cond": 100})
    ajdc.fit(signal_raw[np.newaxis, np.newaxis, ...])
    source_raw = ajdc.transform(signal_raw[np.newaxis, ...])[0]
    blink_idx = 0
    signal_denois_raw = ajdc.inverse_transform(source_raw[np.newaxis, ...],
                                               supp=[blink_idx])[0]

    signal_denois_raw = signal_denois_raw*1e-6

    signal_denois = RawArray(signal_denois_raw, info, verbose=False)
    # signal_denois.plot(duration=3, start=0, n_channels=14,
    #                    scalings={"eeg": 3e1}, color={"eeg": "steelblue"},
    #                    title="Denoised EEG signal by AJDC", show_scalebars=False)
    # plt.show(block=True)
    return signal_denois