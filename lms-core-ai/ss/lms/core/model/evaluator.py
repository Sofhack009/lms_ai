from sklearn.metrics import classification_report, accuracy_score
import numpy as np

class Evaluator:
    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def evaluate(self):
        X_list, y_list = zip(*(self.dataset.unbatch().as_numpy_iterator()))
        X = np.vstack(X_list)
        y_true = np.argmax(np.vstack(y_list), axis=1)
        y_pred = np.argmax(self.model.predict(X), axis=1)
        report = classification_report(y_true, y_pred, output_dict=True) or {}
        acc = accuracy_score(y_true, y_pred)
        return {'accuracy': acc, 'report': report}
