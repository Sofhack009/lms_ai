import pytest
import pandas as pd
import numpy as np
import tensorflow as tf
from ss.lms.core.model.dataloader import DataLoader, DataBundle

@pytest.fixture
def config():
    return {
        'data': {
            'train_path': 'dataset/processed/train_dataset.xlsx',
            'label_column': 'Profile Category'
        },
        'batch_size': 16,
        'shuffle': False,
        'random_seed': 42,
        'validation_split': 0.2,
        'normalize': True
    }

@pytest.fixture
def fake_dataframe():
    return pd.DataFrame({
        'feature_1': np.random.rand(50),
        'feature_2': np.random.rand(50),
        'feature_3': np.random.rand(50),
        'Profile Category': np.random.choice(['A', 'B', 'C', 'D'], size=50)
    })

def test_load_data(monkeypatch, config, fake_dataframe):
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: fake_dataframe)

    loader = DataLoader(config)
    bundle: DataBundle = loader.load_data()
    X, y = next(iter(bundle.train_ds))

    # ✅ TensorFlow-safe assertions
    tf.debugging.assert_all_finite(X, message="NaNs or Infs found in input features")
    tf.debugging.assert_equal(tf.rank(X), 2, message="Input must be 2D tensor")
    tf.debugging.assert_greater(tf.shape(X)[1], tf.constant(0), message="No input features found")
    tf.debugging.assert_equal(tf.shape(y)[1], 4, message="Expected one-hot labels with 4 classes")

    assert X.shape[1] == 3
    assert y.shape[1] == 4
    assert not np.any(tf.math.is_nan(X).numpy())
    assert X.shape[0] <= config['batch_size']

    class_names = loader.get_class_names()
    assert set(class_names) == {'A', 'B', 'C', 'D'}
    assert bundle.num_classes == len(class_names)
    assert isinstance(bundle.train_ds, tf.data.Dataset)