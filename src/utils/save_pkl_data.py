import pickle as pkl
import os


class SavePklData:

    def save_pkl_data(self, path_out, data):
        folder = path_out.split('/')[0]
        os.makedirs(folder, exist_ok=True)
        pkl.dump(data, open(path_out, 'wb'))
