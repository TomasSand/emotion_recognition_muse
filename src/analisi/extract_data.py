import pickle as pkl
from glob import glob
import numpy as np


class ExtractData:
    def __init__(self):
        self.CM = []
        self.Accuracy = []

    def extract_data(self):
        for user in self.results:
            user_name = user.split('/')[-1]
            data = glob(user + '/*.pkl')[0]
            data = pkl.load(open(data, 'rb'))
            accuracy = data[user_name][1]['accuracy']
            self.CM.append(data)
            self.Accuracy.append(accuracy)

        accuracy = np.array(self.Accuracy).mean()
        print(f'global accuracy : {accuracy}')