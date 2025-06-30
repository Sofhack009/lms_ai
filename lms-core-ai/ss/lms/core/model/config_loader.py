"""
Author: LMS-AI Team
Improved ConfigLoader with Pydantic schemas and better integration for backend/ML pipeline.
"""
import os
import yaml
import logging
from typing import Dict, List, Optional
from pydantic import BaseModel, ValidationError
from pathlib import Path

# Initialize logger for tracking events and debugging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------------------------
# Pydantic Config Schemas
# These enforce type checking and provide autocomplete in editors.
# ---------------------------

# Dataset configuration schema
class DataConfig(BaseModel):
    train_path: str  # Path to training dataset
    test_path: Optional[str] = None  # Optional path to test dataset
    valid_path: Optional[str] = None  # Optional path to validation dataset
    label_column: str = "Profile Category"  # Name of the label column
    labels: Optional[List[str]] = None  # Optional list of label classes
    batch_size: int = 32  # Batch size for training
    shuffle: bool = True  # Whether to shuffle the data
    normalize: bool = True  # Whether to normalize the input features
    validation_split: float = 0.2  # Ratio of validation data
    random_seed: int = 42  # Seed for reproducibility

# Callback settings schema (e.g., TensorBoard, EarlyStopping)
class CallbackConfig(BaseModel):
    use_early_stopping: bool = False  # Enable early stopping
    tensorboard_log_dir: str = "logs"  # Directory for tensorboard logs

# Evaluation metric settings
class EvalConfig(BaseModel):
    metrics: List[str] = ["accuracy"]  # List of evaluation metrics

# Model configuration schema (architecture and training params)
class ModelConfig(BaseModel):
    model_type: str = "neural_net"  # Type of model to use
    hidden_units: List[int] = [64, 32]  # List of hidden layer sizes
    dropout: float = 0.3  # Dropout rate
    learning_rate: float = 0.001  # Learning rate
    loss: str = "categorical_crossentropy"  # Loss function
    optimizer: str = "adam"  # Optimizer type
    epochs: int = 20  # Number of training epochs
    input_dim: Optional[int] = None  # Number of input features (optional)
    checkpoint_path: str = "model_checkpoint.keras"  # File path for saving model checkpoint

# Aggregated config containing all components
class FullConfig(BaseModel):
    model: ModelConfig
    data: DataConfig
    callbacks: CallbackConfig = CallbackConfig()
    eval: EvalConfig = EvalConfig()

# ---------------------------
# Default Fallback Config
# These are merged with user configs when values are missing.
# ---------------------------
DEFAULT_CONFIG = {
    "model": {
        "model_type": "neural_net",
        "hidden_units": [64, 32],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "loss": "categorical_crossentropy",
        "optimizer": "adam",
        "epochs": 20,
        "input_dim": 5,
        "checkpoint_path": "model_checkpoint.keras"
    },
    "data": {
        "train_path": "dataset/processed/weighted_score.xlsx",
        "label_column": "Profile Category",
        "batch_size": 32,
        "shuffle": True,
        "normalize": True,
        "validation_split": 0.2,
        "random_seed": 42
    },
    "callbacks": {
        "use_early_stopping": False,
        "tensorboard_log_dir": "logs"
    },
    "eval": {
        "metrics": ["accuracy"]
    }
}

# ---------------------------
# ConfigLoader
# This utility class loads, merges, and validates configurations.
# ---------------------------
class ConfigLoader:
    @staticmethod
    def load_config(path: str) -> FullConfig:
        # Raise error if config file doesn't exist
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")

        # Load YAML content into dictionary
        with open(path, "r") as f:
            user_config = yaml.safe_load(f) or {}

        # Deep merge user config with defaults
        merged_config = ConfigLoader._deep_merge(DEFAULT_CONFIG, user_config)

        try:
            # Validate merged config with Pydantic schemas
            return FullConfig(**merged_config)
        except ValidationError as e:
            logger.error("Invalid configuration: %s", e)
            raise

    @staticmethod
    def _deep_merge(default: Dict, override: Dict) -> Dict:
        # Recursively merge user-specified values into defaults
        result = default.copy()
        for key, value in override.items():
            if isinstance(value, dict) and key in result and isinstance(result[key], dict):
                result[key] = ConfigLoader._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def get_checkpoint_path(config: FullConfig) -> str:
        # Return model checkpoint path; fallback to default if invalid
        path = config.model.checkpoint_path
        if not path or not isinstance(path, str):
            logger.warning("Invalid or missing checkpoint_path. Falling back to default.")
            return DEFAULT_CONFIG["model"]["checkpoint_path"]
        return path

    @staticmethod
    def get_tensorboard_dir(config: FullConfig) -> str:
        # Return directory for TensorBoard logs
        return config.callbacks.tensorboard_log_dir or DEFAULT_CONFIG["callbacks"]["tensorboard_log_dir"]

    @staticmethod
    def load_by_env(env: str = "dev") -> FullConfig:
        # Load environment-specific config (e.g., config/config.dev.yaml)
        path = f"config/config.{env}.yaml"
        return ConfigLoader.load_config(path)
