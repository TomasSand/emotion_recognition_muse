from src_real_time.models.models import Models
from src_real_time.buffer.eeg_buffer import EEGBuffer
from src_real_time.realtime_preprocessing.realtime_preprocessing import RealtimePreprocessing
from src_real_time.prediction.prediction import Prediction

buffer_size = 1290
low_cut_hz = 1
high_cut_hz = 40

load_models = Models()
load_models.load_models(path='final_models')
print('Model loaded')

eeg_manager = EEGBuffer(max_size=buffer_size)
eeg_manager.start_acquisition()

preprocessing = RealtimePreprocessing()
prediction = Prediction()

while True:
    current_data = eeg_manager.get_data()
    if current_data.shape[0] == buffer_size:
        preprocessing.create_raw(eeg=current_data,
                                 filter_low_freq=low_cut_hz, filter_high_freq=high_cut_hz, plot=True)
        prediction.predict(models=load_models.models, X_test=preprocessing.X_test)

