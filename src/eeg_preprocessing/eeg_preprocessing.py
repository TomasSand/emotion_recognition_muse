from src.utils.load_dataframe import LoadDataframe
from src.eeg_preprocessing.eeg_filter import EEGFilter
from src.eeg_preprocessing.extract_epochs import ExtractEpochs
from src.utils.save_pkl_data import SavePklData

class EEGPreprocessing(LoadDataframe, ExtractEpochs, EEGFilter, SavePklData):
    def __init__(self, label_file):
        LoadDataframe.__init__(self)
        ExtractEpochs.__init__(self)
        EEGFilter.__init__(self, label_file=label_file)
        SavePklData.__init__(self)