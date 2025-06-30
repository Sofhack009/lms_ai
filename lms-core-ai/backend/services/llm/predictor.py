import joblib
import numpy as np

class Predictor:
    def __init__(self, model_path="dataset/models/checkpoints/student_model.pkl"):
        self.model = joblib.load(model_path)

    def predict(self, feature_vector):
        probas = self.model.predict_proba([feature_vector])[0]
        class_index = np.argmax(probas)
        return {
            "predicted_class": self.model.classes_[class_index],
            "confidence": float(round(probas[class_index], 3))
        }
