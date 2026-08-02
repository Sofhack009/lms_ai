import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from backend.app.utils.data_loaders import load_and_preprocess_data


class Evaluator:
    def __init__(self, model_path="dataset/models/checkpoints/student_model.pkl"):
        self.model = joblib.load(model_path)

    def evaluate(self, dataset_path):
        X, y = load_and_preprocess_data(dataset_path)
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        y_pred = self.model.predict(X_test)
        return classification_report(y_test, y_pred, output_dict=True)
