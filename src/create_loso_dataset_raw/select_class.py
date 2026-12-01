from src.utils import metadata_utility
import numpy as np
import pandas as pd


def create_df():
    video = pd.read_excel('src/ml/Video_selezionati.xlsx')
    video = video.rename(columns=video.iloc[0]).drop(video.index[0]).reset_index(drop=True)
    # valence = video['AVG_Valence'].astype(float).to_numpy()
    # arousal = video['AVG_Arousal'].astype(float).to_numpy()
    quadranti = video['VAQ_Estimate'].to_numpy()

    classe_1 = np.where(quadranti == 1)
    classe_2 = np.where(quadranti == 2)
    classe_3 = np.where(quadranti == 3)
    classe_4 = np.where(quadranti == 4)

    return classe_1, classe_2, classe_3, classe_4


class SelectClass:
    def __init__(self):
        self.target_emotion = None
        self.classe_1 = None
        self.classe_2 = None
        self.classe_3 = None
        self.classe_4 = None

    def get_class(self):
        self.classe_1, self.classe_2, self.classe_3, self.classe_4 = metadata_utility.create_df()



