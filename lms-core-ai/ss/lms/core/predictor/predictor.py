import tensorflow as tf
import numpy as np

class Predictor:
    def __init__(self, model_path: str):
        self.model = tf.keras.models.load_model(model_path)

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        return self.model.predict(input_data)