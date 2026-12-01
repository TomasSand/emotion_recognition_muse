import os
import mne
import numpy as np
import pandas as pd

def sliding_similarity_raw(big, small):
    n_channels, n_big = big.shape
    _, window_size = small.shape

    scores = []
    for i in range(n_big - window_size + 1):
        window = big[:, i:i + window_size]
        dist = np.linalg.norm(window - small)  # distanza euclidea
        scores.append(dist)

    return np.array(scores)


class ExtractEpochs:
    def __init__(self):
        self.dataset_epochs = {}

    def extract_epochs(self, tmin, tmax, plot):
        for user in self.dataset:
            for idx, session in enumerate(self.dataset[user]):
                print('Filter user', user, 'session', session)
                raw = self.dataset[user][session]['raw']

                if plot:
                    raw.plot(block=True)

                events, event_dict = mne.events_from_annotations(raw)

                epochs = mne.Epochs(raw=raw,
                                    events=events,
                                    event_id=event_dict,
                                    tmin=tmin,
                                    tmax=tmax,
                                    baseline=None,
                                    preload=True,
                                    reject=None,
                                    reject_by_annotation=False,
                                    detrend=0)

                epochs_fixation = epochs['fixation_cross']
                epochs_video = epochs['start_video']


                if user not in self.dataset_epochs:
                    self.dataset_epochs[user] = {}

                # Assicurati che la sessione sia presente per quell'utente
                if session not in self.dataset_epochs[user]:
                    self.dataset_epochs[user][session] = {'epochs_fixation': epochs_fixation,
                                                          'epochs_video': epochs_video}
