from scipy import fftpack
from wyrm import processing as proc
import matplotlib.pyplot as plt
from wyrm import plot as pt

def preproc(dat_train, dat_test):
    fsm = dat_train.fs / 2
    # filtering the data with 0.9 Hz high and 15 Hz low filter to reduce noise
    # Applying butterworth filters accompanied low pass and high pass filter
    # Train
    c, a = proc.signal.butter(8, [15 / fsm], btype='low')
    dat_train = proc.lfilter(dat_train, c, a)
    c, a = proc.signal.butter(8, 0.9 / fsm, btype='high')
    dat_train = proc.lfilter(dat_train, c, a)

    # Test
    c, a = proc.signal.butter(8, [15 / fsm], btype='low')
    dat_test = proc.lfilter(dat_test, c, a)
    c, a = proc.signal.butter(8, 0.9 / fsm, btype='high')
    dat_test = proc.lfilter(dat_test, c, a)

    dat_train = proc.subsample(dat_train, 16, 1)
    dat_test = proc.subsample(dat_test, 16, 1)

    # pt.plot_timeinterval(dat_train)
    # plt.title("Time interval plot for train data after filtering and subsampling")
    # plt.savefig('Train_After_Process.png', dpi=900, format="png", bbox_inches="tight")

    # pt.plot_timeinterval(dat_test)
    # plt.title("Time interval plot for test data after filtering and subsampling")
    # plt.savefig('Test_After_Process.png', dpi=900, format="png", bbox_inches="tight")
    # applying common spatial pattern
    filt, pattern, _ = proc.calculate_csp(dat_train, classes=[0, 1])
    dat_train = proc.apply_csp(dat_train, filt)
    dat_test = proc.apply_csp(dat_test, filt)

    dat_train = proc.variance(dat_train, 1)
    dat_train = proc.logarithm(dat_train)

    dat_test = proc.variance(dat_test, 1)
    dat_test = proc.logarithm(dat_test)

    dat_train = proc.rectify_channels(dat_train)
    dat_test = proc.rectify_channels(dat_test)

    dat_train = proc.square(dat_train)
    dat_test = proc.square(dat_test)

    # pt.plot_timeinterval(dat_train)
    # plt.title("Time interval plot for train data after CSP filter")
    # pt.plot_timeinterval(dat_test)
    # plt.title("Time interval plot for test data after CSP filter")
    # plt.show(block=True)
    return dat_train, dat_test
