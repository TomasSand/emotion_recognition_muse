import numpy as np
from pythonosc import udp_client
from collections import deque

class Prediction:
    def __init__(self, batch_size=32):
        self.client = udp_client.SimpleUDPClient(address='127.0.0.1', port=12345, timeout=10)
        self.max_size_emotion_buffer = 20
        self.emotion_buffer = deque(maxlen=self.max_size_emotion_buffer)

    def predict(self, models, X_test):
        """
        Esegue la predizione con tutti i modelli caricati.
        """

        collected_results = []


        for emotion in models:
            model = models[emotion]
            y_proba, = model.predict_proba(X_test)

            print(f"emotion: {emotion}, y_proba: {y_proba}")

            result = {
                "emotion": emotion,
                "window_probabilities": y_proba,
            }

            collected_results.append(result)

        scores = {}

        for result in collected_results:
            emotion = result["emotion"]
            probabilities = np.asarray(result["window_probabilities"])
            scores[emotion] = float(probabilities[1])

        self.emotion_buffer.append([scores['excited'], scores['relaxation'], scores['sad'], scores['angry']])

        if len(self.emotion_buffer)==self.max_size_emotion_buffer:
            scores = np.mean(self.emotion_buffer, axis=0)
            self.client.send_message("/excited", [scores[0]])
            self.client.send_message("/relaxation", [scores[1]])
            self.client.send_message("/sad", [scores[2]])
            self.client.send_message('/angry', [scores[3]])

            idx_max = np.argmax(scores)
            max_value = scores[idx_max]
            self.client.send_message("/global_emotion", [int(idx_max)])

