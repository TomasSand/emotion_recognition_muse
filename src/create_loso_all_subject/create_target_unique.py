import pandas as pd


class CreateTargetUnique:
    def __init__(self):
        self.user_target_unique = None

    def create_target_unique(self):
        self.all_subject = {'subj_file': list(self.dataset.keys())}
        self.all_subject = pd.DataFrame(self.all_subject)
        self.all_subject['subject_id'] = self.all_subject.index
        # assegnazione di id univoco ad ogni utente del dataset
        self.user_target_unique = self.all_subject['subject_id'].unique()
