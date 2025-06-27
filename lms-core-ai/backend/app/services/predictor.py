import os
import numpy as np
import tensorflow as tf
from typing import List, Sequence, Union
from ss.lms.core.model.config_loader import ConfigLoader
from backend.app.models.schema import ResultResponse

class PredictorService:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = ConfigLoader.load_config(config_path)
        self.model_path = self.config.get("checkpoint_path", "model_checkpoint.keras")
        self.labels = self.config.get("labels", ["A", "B", "C", "D"])
        self.model = self._load_model()
        self.input_dim = self.model.input_shape[-1]

    def _load_model(self) -> tf.keras.Model:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        return tf.keras.models.load_model(self.model_path)

    def predict(self, features: Union[Sequence[float], Sequence[Sequence[float]]]) -> List[dict]:
        if isinstance(features, list) and features and isinstance(features[0], (float, int)):
            features = [features]
        x = np.array(features, dtype=np.float32)

        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Model expects {self.input_dim} features, but got shape {x.shape}")

        preds = self.model.predict(x)
        preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)

        results: List[dict] = []
        for row in preds:
            idx = int(np.argmax(row))
            results.append({
                "label": self.labels[idx],
                "confidence": float(np.max(row))
            })
        return results

    def predict_from_profile(self, processed: dict) -> dict:
        try:
            # Step 1: Extract features in the correct order
            input_vector = [[processed[f"score_{i}"] for i in range(1, 6)]]

            # Step 2: Call existing prediction method
            predictions = self.predict(input_vector)

            # Step 3: Check and unpack result
            if not predictions or not isinstance(predictions, list):
                raise ValueError("Invalid prediction result")

            result = predictions[0]
            return {
                "prediction": result["label"],
                "confidence": result["confidence"]
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Inference failed: {e}")
