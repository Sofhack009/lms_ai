import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class DataLoader:
    def __init__(self, config):
        self.train_path = config['data']['train_path']
        self.label_col = config['data']['label_column']
        self.batch_size = config.get('batch_size', 32)
        self.shuffle = config.get('shuffle', True)
        self.seed = config.get('random_seed', 42)
        self.validation_split = config.get('validation_split', 0.2)
        self.normalize_features = config.get('normalize', True)

        self.label_encoder = None
        self.class_names = []

    def load_data(self):
        # Load file
        _, ext = os.path.splitext(self.train_path)
        if ext == '.csv':
            df = pd.read_csv(self.train_path)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(self.train_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        if self.label_col not in df.columns:
            raise ValueError(f"Label column '{self.label_col}' not found in data")

        # Select numeric features only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col != self.label_col]

        if not feature_cols:
            raise ValueError("No numeric feature columns found")

        # Drop rows with NaNs in features or label
        original_len = len(df)
        df = df.dropna(subset=feature_cols + [self.label_col])
        dropped = original_len - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} rows due to missing values.")

        # Extract features and labels
        X = df[feature_cols].to_numpy(dtype=np.float32)
        y_raw = df[self.label_col].to_numpy()

        # Normalize features
        if self.normalize_features:
            X_mean = X.mean(axis=0)
            X_std = X.std(axis=0)
            X = (X - X_mean) / (X_std + 1e-8)
            logger.info("Feature normalization applied using z-score.")

        # Encode labels
        self.label_encoder = LabelEncoder()
        y_int = self.label_encoder.fit_transform(y_raw)
        self.class_names = self.label_encoder.classes_
        num_classes = len(self.class_names)
        y = tf.keras.utils.to_categorical(y_int, num_classes).astype(np.float32)

        # Split dataset
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.validation_split, random_state=self.seed, stratify=y_int
        )

        logger.info(f"Loaded {len(X_train)} training samples and {len(X_val)} validation samples from {self.train_path}.")
        logger.info(f"Detected {num_classes} class(es): {self.class_names.tolist()}")

        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))

        if self.shuffle:
            train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=self.seed)

        return train_ds.batch(self.batch_size), val_ds.batch(self.batch_size), num_classes

    def get_label_encoder(self):
        return self.label_encoder

    def get_class_names(self):
        return self.class_names
