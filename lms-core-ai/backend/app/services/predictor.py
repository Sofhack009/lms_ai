import os
import numpy as np
import tensorflow as tf
from ss.lms.core.model.config_loader import ConfigLoader
from typing import List, Union

class PredictorService:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)

        self.model_path = self.config.get("checkpoint_path", "model_checkpoint.h5")
        self.labels = self.config.get("labels", ["A", "B", "C", "D"])

        # Load the model
        self.model = self._load_model()

        # Dynamically infer feature dimension from model input
        self.input_dim = self.model.input_shape[-1]

    def _load_model(self) -> tf.keras.Model:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        return tf.keras.models.load_model(self.model_path)

    def predict(self, features: Union[List[float], List[List[float]]]) -> List[dict]:
        """
        Predict labels for given features.

        Supports both single instance (1D list) and batch (2D list).
        """
        # Normalize input to 2D list
        if isinstance(features, list) and features and isinstance(features[0], (float, int)):
            features = [features]

        # Validate shape
        x = np.array(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Model expects {self.input_dim} features, but got shape {x.shape}")

        # Perform prediction
        preds = self.model.predict(x)
        preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)

        # Format results
        results: List[dict] = []
        for row in preds:
            idx = int(np.argmax(row))
            results.append({
                "label": self.labels[idx],
                "confidence": float(np.max(row))
            })
        return results