import json
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold
import pandas as pd
import os
import pickle as pkl

class GridSearch:
    pass

    def training(self, folder_out):
        for user in self.dataset:
            Results = {}
            Results_test_models = {}
            print('user:', user)
            folder_path = folder_out + '/' + user + '/'

            X_train = self.dataset[user]['X_train']
            y_train = self.dataset[user]['y_train']

            X_test = self.dataset[user]['X_test']
            y_test = self.dataset[user]['y_test']

            # X_train = X_train[:, :, 0:X_train.shape[2]-1]
            # X_test = X_test[:, :, 0:X_test.shape[2]-1]
            print(f'X_train shape: {X_train.shape}, X_test shape: {X_test.shape}')


            for clf_name, pipeline in self.classifiers:
                print(f"Running Random Search for {clf_name}")

                # Ottieni la griglia iperparametri per il classificatore corrente
                param_grid = self.param_grids[clf_name]

                # K-fold stratificato
                cv = StratifiedKFold(n_splits=3, random_state=42, shuffle=True)

                # Ricerca randomizzata
                random_search = RandomizedSearchCV(
                    estimator=pipeline,
                    param_distributions=param_grid,
                    n_iter=10,
                    scoring='accuracy',
                    n_jobs=-1,
                    cv=cv,
                    verbose=3,
                    random_state=42,
                    return_train_score=True,
                    refit=True
                )

                # Fit
                random_search.fit(X_train, y_train)

                # Log risultati
                print('Best score:', random_search.best_score_)

                # Organizza risultati
                model_ = random_search.best_estimator_
                score_ = random_search.best_score_
                cv_results_ = pd.DataFrame(random_search.cv_results_)
                cv_results_ = cv_results_.sort_values(by='rank_test_score')

                Results[clf_name] = {
                    'model': model_,
                    'score': score_,
                    'cv_results': cv_results_
                }

            print('Analisi')

            best_model = Results[clf_name]['model']
            best_score = Results[clf_name]['score']

            print(f'Best model: {best_model}, Best Score: {best_score}')

            print('test_score :', best_model.score(X_test, y_test))
            preds = best_model.predict(X_test)
            target_names = ['0', '1']
            CM = confusion_matrix(y_test, preds, labels=best_model.classes_)
            print(CM)
            CR = classification_report(y_test, preds, target_names=target_names, output_dict=True)
            print(CR)

            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
                print(f"Folder '{folder_path}' created.")
            else:
                print(f"Folder '{folder_path}' already exists.")

            Results_test_models.update({user: [CM, CR, best_model, X_train, y_train, X_test, y_test]})
            pkl.dump(Results_test_models, open(folder_path + user + '_results.pkl', 'wb'))

            with open(os.path.join(folder_path, "classification_report.json"), "w") as f:
                json.dump(CR, f, indent=4)

            with open(os.path.join(folder_path, "confusion_matrix.json"), "w") as f:
                json.dump(CM.tolist(), f, indent=4)


