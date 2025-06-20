import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder

class DataLoader:
    def __init__(self, config):
        self.train_path = config['data']['train_path']
        self.label_col = config['data']['label_column']
        self.batch_size = config.get('batch_size', 32)
        self.shuffle = config.get('shuffle', True)
        self.seed = config.get('random_seed', 42)

    def load_data(self):
        _, ext = os.path.splitext(self.train_path)
        if ext == '.csv':
            df = pd.read_csv(self.train_path)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(self.train_path, sheet_name=0)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        # Automatically select numeric feature columns, excluding the label column
        if self.label_col not in df.columns:
            raise ValueError(f"Label column '{self.label_col}' not found in data")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col != self.label_col]
        if not feature_cols:
            raise ValueError("No numeric feature columns found")

        X = df[feature_cols].astype(np.float32).values

        # Encode labels
        y_raw = df[self.label_col].values
        le = LabelEncoder()
        y_int = le.fit_transform(y_raw)  # integer labels
        num_classes = len(le.classes_)
        y = tf.keras.utils.to_categorical(y_int, num_classes).astype(np.float32)

        print(f"Loaded data from {self.train_path}, features: {feature_cols}, shape: {df.shape}")

        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        if self.shuffle:
            dataset = dataset.shuffle(buffer_size=len(df), seed=self.seed)
        dataset = dataset.batch(self.batch_size)
        return dataset, num_classes

