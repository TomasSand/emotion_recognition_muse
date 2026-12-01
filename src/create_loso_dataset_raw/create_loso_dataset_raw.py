from src.utils.load_dataframe import LoadDataframe
from src.create_loso_dataset_raw.create_target_unique import CreateTargetUnique
from src.create_loso_dataset_raw.loso_dataset import LosoDataset
from src.utils.save_pkl_data import SavePklData


class CreateLosoDatasetRaw(LoadDataframe, CreateTargetUnique, LosoDataset, SavePklData):
    def __init__(self):
        LoadDataframe.__init__(self)
        CreateTargetUnique.__init__(self)
        LosoDataset.__init__(self)
        SavePklData.__init__(self)
