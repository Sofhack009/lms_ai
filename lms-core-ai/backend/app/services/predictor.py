import os
import numpy as np
from typing import List, Union, cast
from ss.lms.core.model.config_loader import ConfigLoader, FullConfig
from ss.lms.core.model.model_loader import ModelLoader
from backend.app.models.schema import ResultResponse

class PredictorService:
    def __init__(self, config_path: str = "config/config.yaml"):
        # Load full configuration using Pydantic model
        self.config: FullConfig = ConfigLoader.load_config(config_path)

        # Use typed access to config attributes
        self.model_path = self.config.model.checkpoint_path
        self.labels = self.config.data.labels or ["A", "B", "C", "D"]

        # Load model safely using the model loader utility
        self.model = ModelLoader.load_from_config(self.config.model)
        self.input_dim = self.model.input_shape[-1]


    def predict(self, features: Union[List[float], List[List[float]]]) -> List[dict]:
        # If features is a flat list (1D), wrap it to make it 2D
        if features and isinstance(features[0], (int, float)):
            normalized = cast(List[List[float]] , [features])  # ✅ now explicitly 2D
        else:
            normalized = cast(List[List[float]], features)

        # Use 'normalized' instead of 'features' from now on
        x = np.array(normalized, dtype=np.float32)


        # Validate input shape
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Model expects {self.input_dim} features, but got shape {x.shape}")

        # Run prediction
        preds = self.model.predict(x)

        # Replace NaN or inf with safe values
        preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)

        # Convert to structured response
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
            # Step 1: Extract features in correct order
            input_vector = [[processed[f"score_{i}"] for i in range(1, 6)]]

            # Step 2: Predict using main method
            predictions = self.predict(input_vector)

            # Step 3: Extract top prediction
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
