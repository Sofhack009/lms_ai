import yaml
import os
from typing import Dict

DEFAULT_CONFIG = {
    "model_type": "neural_net",
    "hidden_units": [64, 32],
    "dropout": 0.3,
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 0.001,
    "use_early_stopping": False,
    "checkpoint_path": "model_checkpoint.h5",
    "tensorboard_log_dir": "logs",
    "shuffle": True,
    "random_seed": 42,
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
            user_config = yaml.safe_load(f)

        # Merge with defaults (user config overrides defaults)
        merged_config = ConfigLoader._deep_merge(DEFAULT_CONFIG, user_config)
        return merged_config

    @staticmethod
    def _deep_merge(default: Dict, override: Dict) -> Dict:
        result = default.copy()
        for key, value in override.items():
            if isinstance(value, dict) and key in result:
                result[key] = ConfigLoader._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
