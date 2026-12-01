from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from src.minirocket.grid_search import GridSearch
from src.minirocket.train_all_subject import TrainAllSubject
from src.utils.load_dataframe import LoadDataframe
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
from sktime.transformations.rocket import MiniRocketMultivariate

class MiniRocket(LoadDataframe, GridSearch, TrainAllSubject):
    def __init__(self):
        LoadDataframe.__init__(self)
        GridSearch.__init__(self)

        self.scalers = [MinMaxScaler(), StandardScaler(), RobustScaler()]

        # Pipeline CSP + classifier
        self.classifiers = [
            ('SVC', Pipeline([
                ('MiniRocketMultivariate', MiniRocketMultivariate(random_state=42)),
                ("scaler", StandardScaler()),
                ("SVC", SVC(random_state=42, class_weight='balanced', probability=True, kernel='rbf', gamma='auto')),
                # ('MLP', MLPClassifier(random_state=42, early_stopping=True, max_iter=10000000))
            ]))
        ]

        # Griglie per RandomizedSearchCV
        # Sbloccare selezionando solo il classificatore di interesse altrimenti bisogna inserire una specifica pipeline
        # di selezione del best model non basato solo sui risultati di accuracy ne CV
        self.param_grids = {
            'SVC': {
                'MiniRocketMultivariate__num_kernels': list(np.arange(100, 20000, 100)),
                'MiniRocketMultivariate__max_dilations_per_kernel': list(np.arange(32, 1024, 16)),
                'scaler': self.scalers,
                'SVC__C': np.logspace(-3, 1, 10),
                'SVC__kernel': ['linear', 'rbf'],
                'SVC__gamma': ['auto'],
                'SVC__tol': np.logspace(-4, -1, 4)
            },
            # 'XGB_CSP': {
            #     'MiniRocketMultivariate__num_kernels': list(np.arange(100, 20000, 100)),
            #     'MiniRocketMultivariate__max_dilations_per_kernel': list(np.arange(32, 1024, 16)),
            #     'scaler': self.scalers,
            #     'XGB__n_estimators': [100, 200],
            #     'XGB__max_depth': [3, 6, 9],
            #     'XGB__learning_rate': [0.01, 0.1, 0.2],
            #     'XGB__subsample': [0.8, 1.0],
            #     'XGB__colsample_bytree': [0.8, 1.0],
            #     'XGB__gamma': [0, 0.1],
            #     'XGB__reg_alpha': [0, 0.1],
            #     'XGB__reg_lambda': [1, 2]
            # },
            # 'MLP': {
            #     'MiniRocketMultivariate__num_kernels': list(np.arange(100, 20000, 100)),
            #     'MiniRocketMultivariate__max_dilations_per_kernel': list(np.arange(32, 1024, 16)),
            #     'scaler': self.scalers,
            #     'MLP__hidden_layer_sizes': [(50,), (100,), (100, 50)],
            #     'MLP__activation': ['relu'],
            #     'MLP__alpha': np.logspace(-4, 0, 4),
            #     'MLP__learning_rate': ['adaptive'],
            #     'MLP__solver': ['adam']
            # },
        }



