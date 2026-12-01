import eegprep
import numpy as np
import pandas as pd
from braindecode.preprocessing import (
    EEGPrep,
    Preprocessor,
    exponential_moving_standardize,
    preprocess, RemoveDCOffset, RemoveDrifts, Resample
)
import copy


class BasicPreprocess:
    def __init__(self):
        self.factor_new = 1e-3
        self.init_block_size = 1000
        # Factor to convert from V to uV
        self.factor = 1e6

    def basic_preprocess(self, raw_dataset):
        preprocessors = [
            Preprocessor("pick", picks="eeg"),
            # Preprocessor(
            #     exponential_moving_standardize,
            #     factor_new=self.factor_new,
            #     init_block_size=self.init_block_size,
            # ),
            Preprocessor("resample", sfreq=200, method="fft", npad="auto", ),
            Preprocessor("filter", l_freq=0.5, h_freq=None),
            # Preprocessor("notch_filter", freqs=50.0),
            Preprocessor(lambda data: data * self.factor),
        ]

        preprocess(raw_dataset, preprocessors)
        print()