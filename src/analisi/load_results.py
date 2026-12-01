from glob import glob

class LoadResults:
    def __init__(self):
        self.results = None

    def load_results(self, path):
        self.results = glob(path + '/*')
        print()