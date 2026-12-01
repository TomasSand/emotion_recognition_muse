import numpy as np

def extract_data(subject, dataset, target):
    fixation = []
    stimuli = []
    for user in subject:
        for key in dataset[user].keys():
            label = dataset[user][key].get('label')
            if label==target:
                print(f'extract data for {user}: {key}')
                epochs_fix = dataset[user][key].get('epochs_fixation').get_data(units='uV')
                epochs_vid = dataset[user][key].get('epochs_video').get_data(units='uV')

                fixation.append(epochs_fix)
                stimuli.append(epochs_vid)
            else:
                print(f'non target label')


    fixation = np.concatenate(fixation, axis=0)
    fixation = fixation[:, :, 0:fixation.shape[2]-1]
    fixation_labels = np.zeros(fixation.shape[0])
    stimuli = np.concatenate(stimuli, axis=0)
    stimuli = stimuli[:, :, 0:stimuli.shape[2]-1]
    stimuli_labels = np.ones(stimuli.shape[0])

    X = np.concatenate([fixation, stimuli], axis=0)
    y = np.concatenate([fixation_labels, stimuli_labels], axis=0)


    return X, y


class LosoDatasetAllSubject:
    def __init__(self):
        self.leave_one_subject_out = {}

    def loso_dataset_all_subject(self, target_emotion):
        for idx, subject_ID in enumerate(self.user_target_unique):
            Subject_data = self.all_subject.loc[self.all_subject['subject_id'] == subject_ID].drop(['subject_id'],axis=1)

            X_train, y_train,  = extract_data(Subject_data['subj_file'], self.dataset, target=target_emotion)

            self.leave_one_subject_out[Subject_data.iloc[0]['subj_file']] = {'X_train': X_train, 'y_train': y_train}
