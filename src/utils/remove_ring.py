import mne
import numpy as np
from meegkit.detrend import reduce_ringing
from pyod.models.knn import KNN


def remove_ring(epochs, contamination, threshold):
    epochs_2 = epochs.copy()
    data = epochs_2.get_data()
    data = np.squeeze(data).T
    data = data * 1e6

    # train kNN detector
    clf = KNN(contamination=contamination)
    clf.fit(data)

    # get the prediction labels and outlier scores of the training data
    y_train_scores = clf.decision_scores_  # raw outlier scores

    idx = np.where(y_train_scores > threshold)[0]

    if idx.shape[0] != 0:
        data_2 = epochs.get_data()
        data_2 = np.squeeze(data_2).T
        data_2 = data_2 * 1e6
        y = reduce_ringing(data_2, samples=idx, order=10, threshold=3)
        y = y * 1e-6
        y = y.T
        y = np.expand_dims(y, axis=0)

        ch_names = ['AF3', 'TP9', 'TP10', 'AF4']
        ch_types = ['eeg', 'eeg', 'eeg', 'eeg']
        sfreq = 256.0
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        epochs_2 = mne.EpochsArray(y, info)
        epochs_2.set_montage('standard_1020')
        # epochs_2.plot()
    else:
        epochs_2 = epochs.copy()

    return epochs_2