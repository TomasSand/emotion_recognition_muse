import numpy as np
import re
import pandas as pd
from pyod.models.knn import KNN

from src.eeg_preprocessing.SPA_EEG import SPA

def create_df(label_file):
    video = pd.read_excel(label_file)
    video = video.rename(columns=video.iloc[0]).drop(video.index[0]).reset_index(drop=True)
    quadranti = video['VAQ_Online'].to_numpy()

    classe_1 = np.where(quadranti == 1)
    classe_2 = np.where(quadranti == 2)
    classe_3 = np.where(quadranti == 3)
    classe_4 = np.where(quadranti == 4)

    return classe_1, classe_2, classe_3, classe_4


def extract_class(session):
    n_session = session.split('-')[1]
    number = int(re.search(r'\d+', n_session).group())

    return number


class EEGFilter:
    def __init__(self, label_file):
        self.dataset_preprocessed = {}
        self.bad_user = []
        self.classe_1, self.classe_2, self.classe_3, self.classe_4 = create_df(label_file)

    import numpy as np
    from pyod.models.knn import KNN

    @staticmethod
    def remove_ocular_artifacts(
            epochs,
            contamination=0.03,
            window_samples=50,
            padding_samples=10,
            attenuation=0.1,
            filter_low=0.5,
            filter_high=15.0,
            plot=False
    ):
        """
        Identifica gli artefatti oculari tramite la componente comune di TP9 e TP10
        e ne riduce l'ampiezza rispetto alla media dei campioni precedenti.

        attenuation:
            0.0 = sostituzione completa con la media precedente
            0.2 = conserva il 20% dell'escursione originale
            0.5 = conserva il 50%
            1.0 = nessuna modifica
        """

        if not 0 <= attenuation <= 1:
            raise ValueError("attenuation deve essere compreso tra 0 e 1.")

        required_channels = {'TP9', 'TP10'}

        if not required_channels.issubset(epochs.ch_names):
            raise ValueError(
                "L'oggetto Epochs deve contenere i canali TP9 e TP10."
            )

        epochs_clean = epochs.copy().load_data()

        # Copia utilizzata esclusivamente per rilevare gli artefatti.
        epochs_detection = epochs.copy().load_data()
        epochs_detection.filter(
            l_freq=filter_low,
            h_freq=filter_high,
            picks=['TP9', 'TP10'],
            verbose=False
        )

        # Dati originali in volt, che verranno corretti.
        data = epochs_clean.get_data(copy=True)

        # TP9 e TP10 in µV per facilitare il rilevamento.
        temporal_data = epochs_detection.get_data(
            picks=['TP9', 'TP10'],
            units='uV'
        )

        n_epochs, _, n_times = data.shape

        artifact_masks = np.zeros(
            (n_epochs, n_times),
            dtype=bool
        )

        scores = np.zeros(
            (n_epochs, n_times),
            dtype=float
        )

        thresholds = np.zeros(
            n_epochs,
            dtype=float
        )

        for epoch_idx in range(n_epochs):

            tp9 = temporal_data[epoch_idx, 0]
            tp10 = temporal_data[epoch_idx, 1]

            # Componente comune associata al riferimento frontale Fz.
            virtual_eog = (tp9 + tp10) / 2.0

            # La derivata aiuta a rilevare le variazioni rapide.
            virtual_eog_gradient = np.gradient(virtual_eog)

            detector_data = np.column_stack([
                virtual_eog,
                virtual_eog_gradient
            ])

            detector = KNN(
                contamination=contamination
            )
            detector.fit(detector_data)

            epoch_scores = detector.decision_scores_
            threshold = detector.threshold_

            scores[epoch_idx] = epoch_scores
            thresholds[epoch_idx] = threshold

            outlier_idx = np.where(
                epoch_scores > threshold
            )[0]

            if outlier_idx.size == 0:
                continue

            # Estende ogni rilevamento prima e dopo il campione outlier.
            mask = np.zeros(n_times, dtype=bool)

            for sample_idx in outlier_idx:
                start = max(
                    0,
                    sample_idx - padding_samples
                )
                stop = min(
                    n_times,
                    sample_idx + padding_samples + 1
                )

                mask[start:stop] = True

            artifact_masks[epoch_idx] = mask

            # Trova le regioni contigue riconosciute come artefatto.
            transitions = np.diff(
                np.pad(mask.astype(int), (1, 1))
            )

            region_starts = np.where(
                transitions == 1
            )[0]

            region_ends = (
                    np.where(transitions == -1)[0] - 1
            )

            for start, end in zip(region_starts, region_ends):

                previous_start = max(
                    0,
                    start - window_samples
                )

                previous_samples = data[
                    epoch_idx,
                    :,
                    previous_start:start
                ]

                # Se non esistono campioni precedenti, non corregge la regione.
                if previous_samples.shape[-1] == 0:
                    continue

                # Media dei campioni precedenti, calcolata per ogni canale.
                previous_mean = np.mean(
                    previous_samples,
                    axis=-1,
                    keepdims=True
                )

                artifact_region = data[
                    epoch_idx,
                    :,
                    start:end + 1
                ]

                # Comprime l'ampiezza dell'artefatto attorno alla media precedente.
                corrected_region = (
                        previous_mean
                        + attenuation
                        * (artifact_region - previous_mean)
                )

                data[
                    epoch_idx,
                    :,
                    start:end + 1
                ] = corrected_region

        epochs_clean._data = data

        if plot:
            epochs_clean.plot(block=True)

        return (
            epochs_clean,
            artifact_masks,
            scores,
            thresholds
        )
    def filter_epochs(self, filter_low_freq, filter_high_freq, plot):
        for user in self.dataset:
            for idx, session in enumerate(self.dataset[user]):
                print('Filter user', user, 'session', session)


                epochs_video = self.dataset[user][session]['epochs_video']
                # epochs_video = self.remove_ocular_artifacts(epochs=epochs_video,
                #                                             contamination=0.03,
                #                                             window_samples=50,
                #                                             padding_samples=10,
                #                                             plot=plot)[0]
                epochs_video.filter(filter_low_freq, filter_high_freq, verbose=False)

                epochs_fixation = self.dataset[user][session]['epochs_fixation']
                # epochs_fixation = self.remove_ocular_artifacts(epochs=epochs_fixation,
                #                                                contamination=0.03,
                #                                                window_samples=50,
                #                                                padding_samples=10,
                #                                                plot=plot)[0]
                epochs_fixation.filter(filter_low_freq, filter_high_freq, verbose=False)

                if plot:
                    epochs_video.plot(block=True)
                    epochs_fixation.plot(block=True)

                labels = None

                if session in self.classe_1[0]:
                    labels = 'excited'
                if session in self.classe_2[0]:
                    labels = 'relaxation'
                if session in self.classe_3[0]:
                    labels = 'sad'
                if session in self.classe_4[0]:
                    labels = 'angry'


                if user not in self.dataset_preprocessed:
                    self.dataset_preprocessed[user] = {}

                self.dataset_preprocessed[user][session] = {'epochs_fixation': epochs_fixation,
                                                            'epochs_video': epochs_video,
                                                            'label': labels}
