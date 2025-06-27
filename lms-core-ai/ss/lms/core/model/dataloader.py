"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""


from dataclasses import dataclass
from typing import Optional
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

@dataclass
class DataBundle:
    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    num_classes: int
    class_weights: Optional[dict] = None  # ⬅️ new

    def __iter__(self):
        yield self.train_ds
        yield self.val_ds
        yield self.num_classes


class DataLoader:
    def __init__(self, config: dict):
        self.train_path: str = config['data']['train_path']
        self.label_col: str = config['data']['label_column']
        self.batch_size: int = config.get('batch_size', 32)
        self.shuffle: bool = config.get('shuffle', True)
        self.seed: int = config.get('random_seed', 42)
        self.validation_split: float = config.get('validation_split', 0.2)
        self.normalize_features: bool = config.get('normalize', True)

        self.label_encoder: Optional[LabelEncoder] = None
        self.class_names: list[str] = []

    def load_data(self) -> DataBundle:
        _, ext = os.path.splitext(self.train_path)
        if ext == '.csv':
            df = pd.read_csv(self.train_path)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(self.train_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        #rename the dataset colums 
        df.rename(columns={
            'Cognitive Ability_WeightedScore': 'score_1',
            'Learning Style Fit_WeightedScore': 'score_2',
            'Behavioral Discipline_WeightedScore': 'score_3',
            'Motivation & Emotional_WeightedScore': 'score_4',
            'Creativity & Social_WeightedScore': 'score_5'
        }, inplace=True)

        if self.label_col not in df.columns:
            raise ValueError(f"Label column '{self.label_col}' not found in data")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [f"score_{i}" for i in range(1, 6)]
        missing = [f for f in feature_cols if f not in df.columns]
        if missing:
            raise ValueError(f"Missing expected score fields: {missing}")

        # Drop rows with NaNs
        original_len = len(df)
        df = df.dropna(subset=feature_cols + [self.label_col])
        dropped = original_len - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} rows due to missing values.")

        # Feature + Label Extraction
        X = df[feature_cols].to_numpy(dtype=np.float32)
        y_raw = df[self.label_col].to_numpy()

        # Normalization
        if self.normalize_features:
            X_mean = X.mean(axis=0)
            X_std = X.std(axis=0)
            X = (X - X_mean) / (X_std + 1e-8)
            logger.info("Feature normalization applied using z-score.")

        # Encode Labels
        self.label_encoder = LabelEncoder()
        y_int = self.label_encoder.fit_transform(y_raw)

        #Compute class weight in load_date (New)
        weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_int),
            y=y_int
        )
        class_weight_dict = dict(zip(np.unique(y_int), weights))
        
        self.class_names = self.label_encoder.classes_.tolist()
        num_classes = len(self.class_names)
        y = tf.keras.utils.to_categorical(y_int, num_classes).astype(np.float32)

        # Train-Val Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.validation_split, random_state=self.seed, stratify=y_int
        )

        logger.info(f"Loaded {len(X_train)} training samples and {len(X_val)} validation samples from {self.train_path}.")
        logger.info(f"Detected {num_classes} class(es): {self.class_names}")

        # Create TF datasets
        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))

        if self.shuffle:
            train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=self.seed)

        return DataBundle(
            train_ds=train_ds.batch(self.batch_size),
            val_ds=val_ds.batch(self.batch_size),
            num_classes=num_classes,
            class_weights=class_weight_dict
        )

    def get_label_encoder(self) -> Optional[LabelEncoder]:
        return self.label_encoder

    def get_class_names(self) -> list[str]:
        return self.class_names
