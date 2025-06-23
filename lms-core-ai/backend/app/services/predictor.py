# backend/app/services/predictor.py

import os
import numpy as np
import tensorflow as tf
from ss.lms.core.model.config_loader import ConfigLoader

class PredictorService:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)

        self.model_path = self.config.get("checkpoint_path", "model_checkpoint.h5")
        self.input_dim = self.config.get("input_dim", 7)
        self.labels = self.config.get("labels", ["A", "B", "C", "D"])

        self.model = self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        return tf.keras.models.load_model(self.model_path)

    def predict(self, features: list[list[float]]):
        if not all(len(row) == self.input_dim for row in features):
            raise ValueError(f"Each row must have {self.input_dim} features")

        x = np.array(features, dtype=np.float32)
        preds = self.model.predict(x)
        preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)

        results = [
            {
                "prediction": self.labels[int(np.argmax(row))],
                "confidence": float(np.max(row))
            }
            for row in preds
        ]
        return results
