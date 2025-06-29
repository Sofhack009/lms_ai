"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

from dataclasses import dataclass
from typing import Optional, List, Union
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight
import logging

# Import Pydantic config classes
from ss.lms.core.model.config_loader import FullConfig, ConfigLoader, DEFAULT_CONFIG

# Logging setup
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

@dataclass
class DataBundle:
    """
    A simple dataclass container to bundle the returned datasets and metadata
    from the data loading process.
    """
    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    num_classes: int
    class_weights: Optional[dict] = None

    def __iter__(self):
        # Enables unpacking like: train_ds, val_ds, num_classes = bundle
        yield self.train_ds
        yield self.val_ds
        yield self.num_classes

class DataLoader:
    def __init__(self, config: Union[dict, FullConfig]):
        # Convert dict-based config to FullConfig (Pydantic) if needed
        self.config = self._ensure_full_config(config)
        data_cfg = self.config.data  # Access nested data config

        # Assign configuration values
        self.train_path: str = data_cfg.train_path
        self.label_col: str = data_cfg.label_column
        self.batch_size: int = data_cfg.batch_size
        self.shuffle: bool = data_cfg.shuffle
        self.seed: int = data_cfg.random_seed
        self.validation_split: float = data_cfg.validation_split
        self.normalize_features: bool = data_cfg.normalize

        self.label_encoder: Optional[LabelEncoder] = None
        self.class_names: List[str] = []

    def _ensure_full_config(self, config: Union[dict, FullConfig]) -> FullConfig:
        """
        Ensure that the configuration is a FullConfig object.
        If given a dict, merge with defaults and convert.
        """
        if isinstance(config, FullConfig):
            return config
        merged = ConfigLoader._deep_merge(DEFAULT_CONFIG, config)
        return FullConfig(**merged)

    def load_data(self) -> DataBundle:
        """
        Load, preprocess, and return structured training and validation datasets
        along with class count and class weights.
        """
        # Load data based on file extension
        _, ext = os.path.splitext(self.train_path)
        if ext == '.csv':
            df = pd.read_csv(self.train_path)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(self.train_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        # Rename specific columns to standardized feature names
        df.rename(columns={
            'Cognitive Ability_WeightedScore': 'score_1',
            'Learning Style Fit_WeightedScore': 'score_2',
            'Behavioral Discipline_WeightedScore': 'score_3',
            'Motivation & Emotional_WeightedScore': 'score_4',
            'Creativity & Social_WeightedScore': 'score_5'
        }, inplace=True)

        # Ensure label column exists
        if self.label_col not in df.columns:
            raise ValueError(f"Label column '{self.label_col}' not found in data")

        # Validate that all required feature columns are present
        feature_cols = [f"score_{i}" for i in range(1, 6)]
        missing = [f for f in feature_cols if f not in df.columns]
        if missing:
            raise ValueError(f"Missing expected score fields: {missing}")

        # Drop rows that have missing values in important columns
        original_len = len(df)
        df = df.dropna(subset=feature_cols + [self.label_col])
        dropped = original_len - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} rows due to missing values.")

        # Extract feature matrix X and raw labels y
        X = df[feature_cols].to_numpy(dtype=np.float32)
        y_raw = df[self.label_col].to_numpy()

        # Apply z-score normalization if enabled
        if self.normalize_features:
            X_mean = X.mean(axis=0)
            X_std = X.std(axis=0)
            X = (X - X_mean) / (X_std + 1e-8)
            logger.info("Feature normalization applied using z-score.")

        # Convert string labels to integer class indices
        self.label_encoder = LabelEncoder()
        y_int = self.label_encoder.fit_transform(y_raw)

        # Compute class weights for imbalanced datasets
        weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_int),
            y=y_int
        )
        class_weight_dict = dict(zip(np.unique(y_int), weights))

        # Save class names and total number of classes
        self.class_names = self.label_encoder.classes_.tolist()
        num_classes = len(self.class_names)

        # Convert class indices to one-hot encoded vectors
        y = to_categorical(y_int, num_classes).astype(np.float32)

        # Split into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=self.validation_split,
            random_state=self.seed,
            stratify=y_int
        )

        logger.info(f"Loaded {len(X_train)} training samples and {len(X_val)} validation samples from {self.train_path}.")
        logger.info(f"Detected {num_classes} class(es): {self.class_names}")

        # Convert to TensorFlow Datasets
        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))

        # Shuffle training dataset if configured
        if self.shuffle:
            train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=self.seed)

        # Return a structured bundle of datasets and metadata
        return DataBundle(
            train_ds=train_ds.batch(self.batch_size),
            val_ds=val_ds.batch(self.batch_size),
            num_classes=num_classes,
            class_weights=class_weight_dict
        )

    def get_label_encoder(self) -> Optional[LabelEncoder]:
        """Returns the fitted LabelEncoder object."""
        return self.label_encoder

    def get_class_names(self) -> List[str]:
        """Returns the list of class names as strings."""
        return self.class_names
    def get_num_classes(self) -> int:
        """Returns the total number of classes."""
        return len(self.class_names) if self.class_names else 0