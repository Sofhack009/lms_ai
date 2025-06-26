import pytest
import tempfile
import shutil
import tensorflow as tf
from ss.lms.core.model.trainer import Trainer

@pytest.fixture
def dummy_dataset():
    # Simple (X, y) pairs
    X = tf.random.normal((10, 5))
    y = tf.keras.utils.to_categorical(tf.random.uniform((10,), minval=0, maxval=2, dtype=tf.int32), num_classes=2)
    ds = tf.data.Dataset.from_tensor_slices((X, y)).batch(2)
    return ds

@pytest.fixture
def dummy_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(5,)),
        tf.keras.layers.Dense(10, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    return model

@pytest.fixture
def config_tmpdir():
    tmp_dir = tempfile.mkdtemp()
    yield {
        "epochs": 1,
        "use_early_stopping": True,
        "checkpoint_path": f"{tmp_dir}/best_model.h5",
        "tensorboard_log_dir": tmp_dir,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "loss": "categorical_crossentropy"
    }
    shutil.rmtree(tmp_dir)

def test_trainer_train_runs(dummy_model, dummy_dataset, config_tmpdir):
    trainer = Trainer(dummy_model, dummy_dataset, dummy_dataset, config_tmpdir)
    trainer.train()

def test_optimizer_selection():
    config = {"optimizer": "adam", "learning_rate": 0.01}
    dummy = Trainer(None, None, None, config)
    opt = dummy._get_optimizer()
    assert isinstance(opt, tf.keras.optimizers.Adam)

    config["optimizer"] = "sgd"
    assert isinstance(Trainer(None, None, None, config)._get_optimizer(), tf.keras.optimizers.SGD)

    config["optimizer"] = "rmsprop"
    assert isinstance(Trainer(None, None, None, config)._get_optimizer(), tf.keras.optimizers.RMSprop)

    config["optimizer"] = "invalid"
    with pytest.raises(ValueError):
        Trainer(None, None, None, config)._get_optimizer()

def test_callbacks_created(config_tmpdir, dummy_model, dummy_dataset):
    trainer = Trainer(dummy_model, dummy_dataset, dummy_dataset, config_tmpdir)
    callbacks = trainer._init_callbacks()
    assert any("EarlyStopping" in type(cb).__name__ for cb in callbacks)
    assert any("ModelCheckpoint" in type(cb).__name__ for cb in callbacks)
    assert any("TensorBoard" in type(cb).__name__ for cb in callbacks)
