from src.analisi.load_results import LoadResults
from src.analisi.extract_data import ExtractData

class Analisi(LoadResults, ExtractData):
    def __init__(self):
        LoadResults.__init__(self)
        ExtractData.__init__(self)
