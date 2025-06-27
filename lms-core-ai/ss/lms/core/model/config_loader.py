"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

import yaml
import os
import logging
from typing import Dict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DEFAULT_CONFIG = {
    "model_type": "neural_net",
    "hidden_units": [64, 32],
    "dropout": 0.3,
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 0.001,
    "use_early_stopping": False,
    "checkpoint_path": "model_checkpoint.keras",
    "tensorboard_log_dir": "logs",
    "shuffle": True,
    "random_seed": 42,
    "validation_split": 0.2,
    "normalize": True,
    "data": {
        "train_path": "dataset/processed/weighted_score.xlsx",
        "label_column": "Profile Category"
    }
}

class ConfigLoader:
    @staticmethod
    def load_config(path: str) -> Dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r") as f:
            user_config = yaml.safe_load(f) or {}

        # Merge with defaults (user config overrides defaults)
        merged_config = ConfigLoader._deep_merge(DEFAULT_CONFIG, user_config)

        logger.info("Configuration loaded and merged from: %s", path)
        logger.debug("Final configuration: %s", merged_config)

        return merged_config

    @staticmethod
    def _deep_merge(default: Dict, override: Dict) -> Dict:
        result = default.copy()
        for key, value in override.items():
            if isinstance(value, dict) and key in result and isinstance(result[key], dict):
                result[key] = ConfigLoader._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    @staticmethod
    def get_checkpoint_path(config: Dict) -> str:
        """
        Safely retrieves the model checkpoint path from the config.
        Falls back to default if missing or of invalid type.
        """
        path = config.get("checkpoint_path")
        if not isinstance(path, str) or not path.strip():
            fallback = DEFAULT_CONFIG["checkpoint_path"]
            logger.warning("Invalid or missing checkpoint_path in config. Falling back to default: %s", fallback)
            return fallback
        return path

