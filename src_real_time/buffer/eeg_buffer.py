import threading
import time

import numpy as np
from collections import deque
from pylsl import StreamInlet, resolve_stream


class EEGBuffer:
    def __init__(self, max_size=1280):
        self.max_size = max_size
        self.buffer_2 = []
        self.buffer = deque(maxlen=max_size)
        self.lock = threading.Lock()


    def update(self, inlet):
        while True:
            samples, timestamps = inlet.pull_chunk(timeout=0.1, max_samples=64)
            with self.lock:
                for sample in samples:
                    self.buffer.append(sample)

    def start_acquisition(self):
        streams = resolve_stream('type', 'EEG')
        inlet = StreamInlet(streams[0])
        print('acquisizione iniziata')
        info = inlet.info()

        stream_name = info.name()
        stream_type = info.type()
        channel_count = info.channel_count()
        sampling_rate = info.nominal_srate()
        source_id = info.source_id()

        print("Acquisizione iniziata")
        print("Stream name:", stream_name)
        print("Stream type:", stream_type)
        print("Channels:", channel_count)
        print("Sampling rate:", sampling_rate)
        print("Source ID:", source_id)

        self.thread = threading.Thread(target=self.update, args=(inlet,), daemon=True)
        self.thread.start()

    def get_data(self):
        """Legge i dati attuali senza svuotare il buffer"""
        with self.lock:
            return np.array(list(self.buffer))