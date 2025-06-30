import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from backend.app.utils.data_loaders import load_and_preprocess_data


class Trainer:
    def __init__(self, model_path="dataset/models/checkpoints/student_model.pkl"):
        self.model_path = model_path
        self.model = LogisticRegression()

    def train(self, dataset_path):
        X, y = load_and_preprocess_data(dataset_path)
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=42)
        self.model.fit(X_train, y_train)
        joblib.dump(self.model, self.model_path)
        print(f"✅ Model saved at: {self.model_path}")
