import pytest
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader

@pytest.fixture
def config(tmp_path):
    cfg = {
        'data': {
            'train_path': '/mnt/data/synthetic_student_dataset(update).csv',
            'label_column': 'Profile Category'
        },
        'batch_size': 16,
        'shuffle': False
    }
    return cfg

def test_load_data(config):
    dataset, num_classes = DataLoader(config).load_data()
    batch = next(iter(dataset))
    X, y = batch
    assert X.shape[1] == 7
    assert y.shape[1] == num_classes
