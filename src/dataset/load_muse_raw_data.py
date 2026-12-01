import glob
import json
import os
import mne
import numpy as np
import pandas as pd
import pyxdf
import re


def extract_marker(streams):
    # Identifica i due stream
    marker_stream = next(s for s in streams if s['info']['type'][0] in ['Markers', 'Events'])
    eeg_stream = next(s for s in streams if s['info']['type'][0] == 'EEG')

    return eeg_stream, marker_stream

def correct_session(data):
    if data[0]['time_series'].shape[1] == 5:
        marker = data[1]
        eeg = data[0]

        data[0] = marker
        data[1] = eeg

    return data

def extract_session_number(session_name):
    return int(re.search(r"\d+", session_name).group())

def create_df():
    video = pd.read_excel('Video_selezionati.xlsx')
    video = video.rename(columns=video.iloc[0]).drop(video.index[0]).reset_index(drop=True)
    # valence = video['AVG_Valence'].astype(float).to_numpy()
    # arousal = video['AVG_Arousal'].astype(float).to_numpy()
    quadranti = video['VAQ_Estimate'].to_numpy()

    classe_1 = np.where(quadranti == 1)
    classe_2 = np.where(quadranti == 2)
    classe_3 = np.where(quadranti == 3)
    classe_4 = np.where(quadranti == 4)

    # video = pd.read_excel('Self assessment_emotive 1.xls')
    # conditions = [
    #     (video['Valence'] >= 5) & (video['Arousal'] >= 5),
    #     (video['Valence'] >= 5) & (video['Arousal'] <= 5),
    #     (video['Valence'] <= 5) & (video['Arousal'] <= 5),
    #     (video['Valence'] <= 5) & (video['Arousal'] >= 5),
    # ]
    #
    # values = [1, 1, 2, 2]
    #
    # video['quadranti'] = np.select(conditions, values)

    return classe_1, classe_2, classe_3, classe_4


class LoadMuseRawData:
    def __init__(self):
        self.dataset = {}
        self.bad_user = []
        self.class1, self.class2, self.class3, self.class4 = create_df()

    def load_muse_raw_data(self, marker_0, marker_1):
        for session in self.data_user:
            user_session = glob.glob(session + '/*')
            user_session.sort(key=os.path.getmtime)
            user_name = session.split('/')[-1]

            for session_number in user_session:
                session_number_ = session_number.split('/')[-1]
                print(f'user : {user_name}, session :{session_number_}')
                path = glob.glob(session_number + '/eeg' + '/*.xdf')[0]
                data, header = pyxdf.load_xdf(path,
                                              verbose=False,
                                              synchronize_clocks=False,
                                              dejitter_timestamps=True,
                                              handle_clock_resets=True
                                              )

                data = correct_session(data)

                eeg_stream = data[1]

                sfreq = 256

                eeg = eeg_stream['time_series']
                eeg = eeg[:, 0:4].T
                eeg = eeg * 1e-6

                ch_names = ['TP9', 'AF7', 'AF8', 'TP10']
                ch_types = ['eeg'] * len(ch_names)

                info = mne.create_info(
                    ch_names=ch_names,
                    sfreq=sfreq,
                    ch_types=ch_types
                )

                raw = mne.io.RawArray(eeg, info)
                raw.set_montage('standard_1020')

                session_num = session_number_.split('_')[-1]
                session_number = extract_session_number(session_num) - 1

                duration = [
                    0.01,
                    0.01
                ]

                description = [
                    "fixation_cross",
                    'start_video'
                ]


                annot_new = mne.Annotations(
                    onset=[marker_0, marker_1],
                    duration=duration,
                    description=description
                )

                raw.set_annotations(annot_new)

                times = raw.n_times
                duration = times/raw.info['sfreq']

                if duration > 30:

                    user_name = session.split('/')
                    user_name = user_name[1].split('-')[1]

                    if user_name not in self.dataset:
                        self.dataset[user_name] = {}

                    self.dataset[user_name][session_number] = {'raw': raw}

                else:
                    self.bad_user.append(user_name + '_trial: ' + str(session_number))

        with open(os.path.join('dataset', "bad_user_trials.json"), "w") as f:
            json.dump(self.bad_user, f, indent=4)