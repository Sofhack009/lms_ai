import os
import pytest
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from ss.lms.core.model.trainer import Trainer
from types import SimpleNamespace

# Fixture to set up dummy config
def dummy_config(tmp_path):
    return SimpleNamespace(
        model=SimpleNamespace(
            epochs=2,
            loss='sparse_categorical_crossentropy',
            optimizer='adam',
            learning_rate=0.001,
            checkpoint_path=os.path.join(tmp_path, "checkpoints", "model.keras")
        ),
        eval=SimpleNamespace(
            metrics=['accuracy']
        ),
        callbacks=SimpleNamespace(
            use_early_stopping=True,
            tensorboard_log_dir=os.path.join(tmp_path, "logs")
        ),
        experiment_name="test_exp"
    )

# Fixture to create a small dummy dataset
def dummy_datasets():
    x_train = np.random.rand(100, 5)
    y_train = np.random.randint(0, 3, 100)
    x_val = np.random.rand(20, 5)
    y_val = np.random.randint(0, 3, 20)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(16)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(16)

    return train_ds, val_ds

# Fixture to create a simple Keras model
def dummy_model():
    model = Sequential([
        Dense(16, activation='relu', input_shape=(5,)),
        Dense(3, activation='softmax')
    ])
    return model

# Test case for training and versioned model saving
def test_trainer_versioned_model(tmp_path):
    config = dummy_config(tmp_path)
    train_ds, val_ds = dummy_datasets()
    model = dummy_model()

    trainer = Trainer(model, train_ds, val_ds, config)
    trainer.train()

    # Check if versioned model file exists
    checkpoint_dir = os.path.dirname(config.model.checkpoint_path)
    saved_models = [f for f in os.listdir(checkpoint_dir) if f.startswith("model_v") and f.endswith(".keras")]

    assert len(saved_models) == 1
    assert os.path.exists(os.path.join(checkpoint_dir, saved_models[0]))

    # Optional: check if log dir exists
    assert os.path.exists(config.callbacks.tensorboard_log_dir)

    print(f"Test passed: Model saved as {saved_models[0]}")
