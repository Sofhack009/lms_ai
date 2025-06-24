import pytest
from ss.lms.core.model.model_factory import ModelFactory
import tensorflow as tf

def test_build_model():
    config = {'hidden_units': [16, 8], 'dropout': 0.1, 'learning_rate': 0.001}
    factory = ModelFactory(config, input_dim=7, num_classes=4)
    model = factory.build_model()
    assert isinstance(model, tf.keras.Model)
