import numpy as np
from matplotlib import pyplot as plt


def plot_psd(trials_PSD, freqs, chan_ind, chan_lab=None, maxy=None):
    '''
    Plots PSD data calculated with psd().

    Parameters
    ----------
    trials : 3d-array
        The PSD data, as returned by psd()
    freqs : list of floats
        The frequencies for which the PSD is defined, as returned by psd()
    chan_ind : list of integers
        The indices of the channels to plot
    chan_lab : list of strings
        (optional) List of names for each channel
    maxy : float
        (optional) Limit the y-axis to this value
    '''
    plt.figure(figsize=(12, 5))

    nchans = len(chan_ind)

    # Maximum of 3 plots per row
    nrows = int(np.ceil(nchans / 3))
    ncols = min(3, nchans)

    # Enumerate over the channels
    for i, ch in enumerate(chan_ind):
        # Figure out which subplot to draw to
        plt.subplot(nrows, ncols, i + 1)

        # Plot the PSD for each class
        for cl in trials_PSD.keys():
            if cl == 'left':
                l = np.mean(trials_PSD[cl][ch, :, :], axis=1)
            if cl == 'right':
                r = np.mean(trials_PSD[cl][ch, :, :], axis=1)

            plt.plot(freqs, np.mean(trials_PSD[cl][ch, :, :], axis=1), label=cl)

        # All plot decoration below...

        plt.xlim(1, 30)

        if maxy != None:
            plt.ylim(0, maxy)

        plt.grid()

        plt.xlabel('Frequency (Hz)')

        if chan_lab == None:
            plt.title('Channel %d' % (ch + 1))
        else:
            plt.title(chan_lab[i])

        plt.legend()

    plt.tight_layout()
    plt.show(block=True)


def plot_scatter(right, left):
    cl_lab = ['left', 'right']
    plt.figure()
    plt.scatter(left[0, :], left[-1, :], color='b')
    plt.scatter(right[0, :], right[-1, :], color='r')
    plt.xlabel('Last component')
    plt.ylabel('First component')
    plt.legend(cl_lab)
    plt.show(block=True)

    left_1 = left[0, :]
    left_2 = left[-1, :]

    left_components = np.vstack([left_1, left_2]).T

    right_1 = right[0, :]
    right_2 = right[-1, :]

    right_components = np.vstack([right_1, right_2]).T

    return left_components, right_components


def plot_scatter_pyrieman(right, left):
    cl_lab = ['left', 'right']
    plt.figure()
    plt.scatter(left[:, 0], left[:, -1], color='b')
    plt.scatter(right[:, 0], right[:, -1], color='r')
    plt.xlabel('Last component')
    plt.ylabel('First component')
    plt.legend(cl_lab)
    plt.show(block=True)

    left_1 = left[:, 0]
    left_2 = left[:, -1]

    left_components = np.vstack([left_1, left_2]).T

    right_1 = right[:, 0]
    right_2 = right[:, -1]

    right_components = np.vstack([right_1, right_2]).T

    return left_components, right_components


