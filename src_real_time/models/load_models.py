import glob
import pickle as pkl


class LoadModels:
    def __init__(self):
        self.models = {'excited': {}, 'relaxation': {}, 'sad': {}, 'angry': {}}


    def load_models(self, path):
        models = glob.glob(path + '/*')
        models.sort()

        for path in models:
            emotion_name = path.split('/')[-1]
            print(path)
            emo_name = emotion_name.split('_')[-1]

            path_model = path + '/_results.pkl'
            model = pkl.load(open(path_model, 'rb'))
            model = model[path + '/'][2]
            self.models[emo_name] = model

            print(
                f"Caricato: emotion={emotion_name}, "
            )

