import numpy as np


def reshape_data(trials):
    # reshape data from (trial x channels x sample) to (channels x samples x trials)
    trials = np.swapaxes(trials, 1, 0)
    trials = np.swapaxes(trials, 2, 1)

    return trials
