import pandas as pd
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
        df = pd.read_csv(self.train_path)
        X = df.drop(columns=[self.label_col]).values
        y_raw = df[self.label_col].values
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        num_classes = len(le.classes_)
        y = tf.keras.utils.to_categorical(y, num_classes)
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        if self.shuffle:
            dataset = dataset.shuffle(buffer_size=len(df), seed=self.seed)
        dataset = dataset.batch(self.batch_size)
        return dataset, num_classes