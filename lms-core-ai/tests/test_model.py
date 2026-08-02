import pytest
import tensorflow as tf
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.config_loader import ConfigLoader

@pytest.fixture
def model_config():
    return ConfigLoader.load_config("config/config.yaml")

def test_model_build_and_forward(model_config):
    factory = ModelFactory(
        model_config, 
        input_dim=model_config['model']['input_dim'], 
        num_classes=len(model_config['data']['labels'])
    )
    model = factory.build_model()

    input_dim = model_config['model']['input_dim']
    dummy_input = tf.random.uniform((2, input_dim), dtype=tf.float32)

    output = model(dummy_input)
    assert output.shape[-1] == len(model_config['data']['labels']), "Output dim mismatch"

def test_checkpoint_path_resolves():
    # Construct a minimal FullConfig-like object as expected by get_checkpoint_path
    class DummyConfig(dict):
        def __getitem__(self, key):
            return self.get(key, None)

    config = DummyConfig({"checkpoint_path": "my_model.keras"})
    assert ConfigLoader.get_checkpoint_path(config) == "my_model.keras"

    config = DummyConfig({"checkpoint_path": None})
    assert ConfigLoader.get_checkpoint_path(config) == "model_checkpoint.keras"

    config = DummyConfig()
    assert ConfigLoader.get_checkpoint_path(config) == "model_checkpoint.keras"