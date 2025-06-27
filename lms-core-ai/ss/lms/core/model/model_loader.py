"""
Author: LMS-AI Team
Description: Safe model loader with support for modern '.keras' format and fallbacks.
"""

import os
import logging
from tensorflow.keras.models import load_model

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class ModelLoader:
    @staticmethod
    def load(checkpoint_path: str):
        """
        Loads a Keras model from the given path, with fallback to '.keras' if needed.

        Args:
            checkpoint_path (str): Path to the model file (.keras or .h5)

        Returns:
            model (tf.keras.Model): Loaded model instance
        """
        # Ensure extension is valid
        base_path, ext = os.path.splitext(checkpoint_path)
        valid_exts = [".keras", ".h5"]

        if ext not in valid_exts:
            logger.warning("Unsupported extension '%s'. Switching to '.keras'", ext)
            checkpoint_path = base_path + ".keras"

        # Check if file exists, else fallback
        if not os.path.exists(checkpoint_path):
            fallback = base_path + ".keras"
            if os.path.exists(fallback):
                logger.warning("File not found: %s. Using fallback: %s", checkpoint_path, fallback)
                checkpoint_path = fallback
            else:
                raise FileNotFoundError(f"Model file not found at: {checkpoint_path} or {fallback}")

        logger.info("Loading model from: %s", checkpoint_path)
        return load_model(checkpoint_path)
