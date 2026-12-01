from src.dataset.dataset import Dataset
from src.eeg_preprocessing.eeg_preprocessing import EEGPreprocessing
from src.create_loso_dataset_raw.create_loso_dataset_raw import CreateLosoDatasetRaw
from src.minirocket.minirocket import MiniRocket
from src.analisi.analisi import Analisi
from src.create_loso_all_subject.create_loso_all_subject import CreateLosoAllSubject

low_cut_hz = 1
high_cut_hz = 40

dataset = Dataset()
dataset.load_user_path(path_in='Dati_Utenti')
dataset.load_muse_raw_data(marker_0=0, marker_1=10)
dataset.save_pkl_data(path_out='dataset/dataset.pkl', data=dataset.dataset)


preprocessing = EEGPreprocessing(label_file='Video_selezionati.xlsx')
preprocessing.load_dataframe(path_in='dataset/dataset.pkl')
preprocessing.extract_epochs(tmin=0, tmax=5, plot=False)
preprocessing.save_pkl_data(path_out='dataset/dataset_epochs.pkl', data=preprocessing.dataset_epochs)
preprocessing.load_dataframe(path_in='dataset/dataset_epochs.pkl')
preprocessing.filter_epochs(filter_low_freq=low_cut_hz, filter_high_freq=high_cut_hz, plot=False)
preprocessing.save_pkl_data(path_out='dataset/dataset_filtered.pkl', data=preprocessing.dataset_preprocessed)

emo = 'angry'
# loso = CreateLosoDatasetRaw()
# loso.load_dataframe(path_in='dataset/dataset_filtered.pkl')
# loso.create_target_unique()
# loso.loso_dataset(target_emotion=[emo])
# loso.save_pkl_data(path_out='dataset/dataset_loso.pkl', data=loso.leave_one_subject_out)

minirocket = MiniRocket()
minirocket.load_dataframe(path_in='dataset/dataset_loso.pkl')
minirocket.training(folder_out=f'model_{emo}_2')

# analisi = Analisi()
# analisi.load_results(path=f'model_{emo}_2')
# analisi.extract_data()
# print()


emotion = ['excited', 'relaxation', 'sad', 'angry']
for emo in emotion:
    loso_dataset_all_subject = CreateLosoAllSubject()
    loso_dataset_all_subject.load_dataframe(path_in='dataset/dataset_filtered.pkl')
    loso_dataset_all_subject.create_target_unique()
    loso_dataset_all_subject.loso_dataset_all_subject(target_emotion=emo)
    loso_dataset_all_subject.save_pkl_data(path_out=f'dataset/dataset_loso_{emo}.pkl', data=loso_dataset_all_subject.leave_one_subject_out)

    emotion = ['excited', 'relaxation', 'sad', 'angry']
    minirocket = MiniRocket()
    minirocket.load_dataframe(path_in=f"dataset/dataset_loso_{emo}.pkl")
    minirocket.training_all_subject(folder_out=f'final_models/final_model_{emo}')
