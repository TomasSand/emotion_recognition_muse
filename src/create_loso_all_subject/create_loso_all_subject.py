from src.utils.load_dataframe import LoadDataframe
from src.create_loso_all_subject.create_target_unique import CreateTargetUnique
from src.create_loso_all_subject.loso_dataset_all_subject import LosoDatasetAllSubject
from src.utils.save_pkl_data import SavePklData

class CreateLosoAllSubject(LoadDataframe, CreateTargetUnique, LosoDatasetAllSubject, SavePklData):
    def __init__(self):
        LoadDataframe.__init__(self)
        CreateTargetUnique.__init__(self)
        LosoDatasetAllSubject.__init__(self)
        SavePklData.__init__(self)
