# EEG Emotion Recognition with Muse 2 (NeuroSense)

Code for recognizing emotional states from a low-cost, 4-electrode EEG headset (Muse 2), both offline and in real time. It accompanies the paper *NeuroSense: A Novel EEG Dataset Utilizing Low-Cost, Sparse Electrode Devices for Emotion Exploration*, published in IEEE Access (see [Publication](#publication)).

## The study

30 healthy participants (50% female, aged 19–30) watched 40 one-minute music videos while their EEG was recorded with a Muse 2 (TP9, AF7, AF8, TP10, 256 Hz), and rated arousal, valence, dominance, liking and familiarity. Stimulus selection follows the DEAP protocol. The study was approved by the Local Ethical Committee of the University of Bari, and participants gave informed consent.

## Data availability

**This repository contains no EEG recordings, participant information or trained models.** The NeuroSense dataset can be requested at <https://sisinflab.poliba.it/neurosense-dataset-request/>.

## Pipeline in this code

1. **Loading** (`src/dataset`). XDF recordings are read into MNE objects.
2. **Epoching and filtering** (`src/eeg_preprocessing`). A 5-second baseline epoch and a 5-second stimulus epoch per trial, band-pass filtered at 1–40 Hz.
3. **Labels.** Each video is assigned to a quadrant of Russell's circumplex model: `excited`, `relaxation`, `sad` or `angry`.
4. **Classification** (`src/minirocket`). For each quadrant, a binary baseline-versus-stimulus classifier: MiniRocket features, scaling and an SVM, tuned with randomized search and 3-fold cross-validation. Both leave-one-subject-out training and a pooled all-subject model are implemented.
5. **Real time** (`src_real_time`). EEG is read from a Lab Streaming Layer stream, the four models score 5-second windows, and the average of the last 20 predictions is sent over OSC to a Max/MSP interface.

The code reflects later development and differs from the paper in places (for example the filter band and the pooled models), so it should not be expected to reproduce the published figures exactly.

## Repository contents

| Path | Description |
| --- | --- |
| `main.py` | Offline preprocessing and training |
| `main_real_time.py` | Real-time classification |
| `analisi.py` | Mean accuracy of the saved results |
| `src/` | Offline pipeline modules |
| `src_real_time/` | Buffering, preprocessing and prediction for real time |
| `GUI/` | Max/MSP patches |

The images used by the patches are not included, so you need to replace them with your own.

## Setup

```bash
pip install -r requirements.txt
```

The code also imports `pylsl` and `python-osc`, and needs `openpyxl` to read the label spreadsheet:

```bash
pip install pylsl python-osc openpyxl
```

[Max/MSP](https://cycling74.com/products/max) is needed for the graphical interface.

## Expected local files

These are not part of the repository:

```
Dati_Utenti/sub-<ID>/ses-S<NNN>/eeg/*.xdf   # EEG recordings
Video_selezionati.xlsx                      # video list with quadrant labels (column VAQ_Online)
dataset/                                    # intermediate files (create the empty folder)
final_models/                               # trained models, produced by main.py
```

## Usage

Offline training:

```bash
python main.py
```

Some steps in `main.py` are commented out or tied to one emotion. In particular, the leave-one-subject-out run reads `dataset/dataset_loso.pkl`, so enable the block that creates it, or comment out that run, before the first execution.

Real-time classification, after training, with the Muse 2 already streaming over LSL and the Max patch open:

```bash
python main_real_time.py
```

OSC messages are sent to `127.0.0.1:12345`: `/excited`, `/relaxation`, `/sad`, `/angry` and `/global_emotion` (index of the highest score).

## Publication

T. Colafiglio, A. Lombardi, P. Sorino, E. Brattico, D. Lofù, D. Danese, E. Di Sciascio, T. Di Noia, F. Narducci, "NeuroSense: A Novel EEG Dataset Utilizing Low-Cost, Sparse Electrode Devices for Emotion Exploration", *IEEE Access*, vol. 12, pp. 159296–159315, 2024.

- [Paper on IEEE Xplore](https://ieeexplore.ieee.org/document/10737340) · [PDF](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10737340)
- DOI: [10.1109/ACCESS.2024.3487932](https://doi.org/10.1109/ACCESS.2024.3487932)

```bibtex
@article{colafiglio2024neurosense,
  author  = {Colafiglio, Tommaso and Lombardi, Angela and Sorino, Paolo and Brattico, Elvira and Lof{\`u}, Domenico and Danese, Danilo and Di Sciascio, Eugenio and Di Noia, Tommaso and Narducci, Fedelucio},
  title   = {NeuroSense: A Novel EEG Dataset Utilizing Low-Cost, Sparse Electrode Devices for Emotion Exploration},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {159296--159315},
  year    = {2024},
  doi     = {10.1109/ACCESS.2024.3487932}
}
```
