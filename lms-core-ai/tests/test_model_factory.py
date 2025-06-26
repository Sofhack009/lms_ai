import pytest
from ss.lms.core.model.model_factory import ModelFactory
import tensorflow as tf

@pytest.fixture
def model_config():
    return {
        "model": {
            "hidden_units": [64, 32],
            "dropout": 0.3,
            "learning_rate": 0.001,
            "input_dim": 20
        },
        "data": {
            "labels": ["A", "B", "C", "D"]
        }
    }

def test_model_factory_build_and_forward(model_config):
    factory = ModelFactory(
        config=model_config["model"],
        input_dim=model_config["model"]["input_dim"],
        num_classes=len(model_config["data"]["labels"])
    )
    model = factory.build_model()
    dummy_input = tf.random.uniform((2, model_config["model"]["input_dim"]), dtype=tf.float32)
    output = model(dummy_input)
    assert output.shape == (2, len(model_config["data"]["labels"]))

    