import sys
from pathlib import Path
import os
from ss.lms.core.model.config_loader import ConfigLoader, ModelConfig

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))                      
sys.path.insert(0, str(project_root / "backend" / "app"))
sys.path.insert(0, str(project_root / "backend" / "utils"))
sys.path.insert(0, str(project_root / "backend" / "models"))


def test_model_config_structure():
    config = ConfigLoader.load_config("config/config.yaml")
    assert isinstance(config.model, ModelConfig)
    assert hasattr(config.model, "hidden_units")
    assert isinstance(config.model.hidden_units, list)
