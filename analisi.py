from src.analisi.analisi import Analisi

emo = 'excited'
# analisi_1 = Analisi()
# analisi_1.load_results(path=f'model_{emo}')
# analisi_1.extract_data()


# analisi_2 = Analisi()
# analisi_2.load_results(path=f'model_{emo}_2')
# analisi_2.extract_data()

analisi_2 = Analisi()
analisi_2.load_results(path=f'final_models/')
analisi_2.extract_data()