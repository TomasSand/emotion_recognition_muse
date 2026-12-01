import numpy as np

def extract_data(subject, dataset, target):
    fixation = []
    stimuli = []
    for user in subject:
        for key in dataset[user].keys():
            label = dataset[user][key].get('label')
            if label==target[0]:
                print(f'extract data for {user}: {key}')
                epochs_fix = dataset[user][key].get('epochs_fixation')
                epochs_vid = dataset[user][key].get('epochs_video')

                fixation.append(epochs_fix)
                stimuli.append(epochs_vid)
            else:
                print(f'non target label')


    fixation = np.concatenate(fixation, axis=0)
    fixation_labels = np.zeros(fixation.shape[0])
    stimuli = np.concatenate(stimuli, axis=0)
    stimuli_labels = np.ones(stimuli.shape[0])

    X = np.concatenate([fixation, stimuli], axis=0)
    y = np.concatenate([fixation_labels, stimuli_labels], axis=0)


    return X, y


class LosoDataset:
    def __init__(self):
        self.leave_one_subject_out = {}

    def loso_dataset(self, target_emotion):
        for idx, subject_ID in enumerate(self.user_target_unique):
            # il train ha tutti i soggetti tranne quello su cui si testa il modello
            Subject_train = self.all_subject.loc[self.all_subject['subject_id'] != subject_ID].drop(['subject_id'],
                                                                                                    axis=1)
            Subject_test = self.all_subject.loc[self.all_subject['subject_id'] == subject_ID].drop(['subject_id'],
                                                                                                   axis=1)

            X_train, y_train,  = extract_data(Subject_train['subj_file'], self.dataset, target=target_emotion)
            X_test, y_test = extract_data(Subject_test['subj_file'], self.dataset, target=target_emotion)

            self.leave_one_subject_out[Subject_test.iloc[0]['subj_file']] = {'X_train': X_train, 'y_train': y_train,
                                                                             'X_test': X_test, 'y_test': y_test,
                                                                             }
