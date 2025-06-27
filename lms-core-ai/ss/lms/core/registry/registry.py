from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.metrics.classification import compute_metrics

REGISTRY = {
    "model_factory": ModelFactory,
    "classification_metrics": compute_metrics,
}

def get_component(name: str):
    if name not in REGISTRY:
        raise ValueError(f"Component '{name}' not found in registry.")
    return REGISTRY[name]