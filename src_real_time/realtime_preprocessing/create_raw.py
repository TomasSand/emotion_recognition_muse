import mne
import numpy as np
import numpy as np
from pyod.models.knn import KNN


class CreateRaw:
    def __init__(self):
        self.X_test = None
        self.raw = None
        self.factor_new = 1e-3
        self.init_block_size = 1000
        self.factor = 1e6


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

    def create_raw(self, eeg, filter_low_freq, filter_high_freq, plot):
        eeg = eeg[:, 0:4].T
        dataEEG = eeg * 1e-6
        ch_names = ['TP9', 'AF7', 'AF8', 'TP10']
        ch_types = ['eeg'] * len(ch_names)
        info = mne.create_info(
            ch_names=ch_names,
            sfreq=256,
            ch_types=ch_types,
            verbose=False
        )

        raw = mne.io.RawArray(dataEEG, info, verbose=False)
        raw.set_montage('standard_1020')

        epochs_test = mne.make_fixed_length_epochs(raw, duration=5, preload=True, verbose=False)
        # epochs_test = self.remove_ocular_artifacts(epochs=epochs_test,
        #                                                contamination=0.03,
        #                                                window_samples=50,
        #                                                padding_samples=10,
        #                                                plot=plot)[0]
        epochs_test.filter(filter_low_freq, filter_high_freq, verbose=False)

        self.X_test = epochs_test.get_data(units='uV')
