import pytest
import tensorflow as tf
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer
from tensorflow.data import Dataset

class DummyModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.dense = tf.keras.layers.Dense(1, input_shape=(7,))

    def call(self, inputs):
        return self.dense(inputs)

@pytest.fixture
def dataset():
    X = tf.random.uniform((10, 7))
    y = tf.random.uniform((10, 1))
    ds = Dataset.from_tensor_slices((X, y)).batch(5)
    return ds

def test_train_runs(dataset, tmp_path):
    model = DummyModel()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])  # ✅ Add this line

    config = {
        'epochs': 1,
        'checkpoint_path': str(tmp_path / 'ckpt.h5'),
        'use_early_stopping': False,
        'tensorboard_log_dir': '/tmp/logs'
    }

    trainer = Trainer(model, dataset, config)
    trainer.train()  # ✅ Should now run without error
