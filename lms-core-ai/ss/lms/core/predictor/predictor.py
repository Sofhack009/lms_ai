"""
Author: LMS-AI Team
Description: Predicts outcomes using a trained model and structured input.
"""

import numpy as np
from ss.lms.core.model.model_loader import ModelLoader
from ss.lms.core.model.config_loader import ModelConfig
from typing import Optional
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Model

class Predictor:
    def __init__(self, config: ModelConfig, label_encoder: Optional[LabelEncoder] = None):
        
        # Load the trained model from config
        loaded_model = ModelLoader.load_from_config(config)
        if not isinstance(loaded_model, Model):
            raise ValueError("Loaded model is not a valid Keras Model instance")

        self.model: Model = loaded_model
        self.label_encoder = label_encoder

    def predict(self, input_data: np.ndarray, return_label: bool = True) -> np.ndarray:
        """
        Run predictions on input data.

        Args:
            input_data (np.ndarray): 2D input array (batch_size, input_dim)
            return_label (bool): Whether to return class labels instead of raw softmax

        Returns:
            np.ndarray: predicted class indices or labels
        """
        if input_data.ndim != 2:
            raise ValueError("Expected input_data to be 2D (batch_size, input_dim)")

        probs = self.model.predict(input_data)
        preds = np.argmax(probs, axis=1)

        if return_label and self.label_encoder:
            return self.label_encoder.inverse_transform(preds)

        return preds
