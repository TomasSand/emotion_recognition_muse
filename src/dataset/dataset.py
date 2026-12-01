from src.dataset.load_user_path import LoadUserPath
from src.dataset.load_muse_raw_data import LoadMuseRawData
from src.dataset.create_mne_raw import CreateRaw
from src.utils.save_pkl_data import SavePklData

class Dataset(LoadUserPath, LoadMuseRawData, CreateRaw, SavePklData):
    def __init__(self):
        LoadUserPath.__init__(self)
        LoadMuseRawData.__init__(self)
        CreateRaw.__init__(self)
        SavePklData.__init__(self)