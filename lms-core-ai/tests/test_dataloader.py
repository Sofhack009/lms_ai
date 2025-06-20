import pytest
import pandas as pd
from ss.lms.core.model.dataloader import DataLoader

@pytest.fixture
def config(tmp_path):
    return {
        'data': {
            'train_path': 'dataset/processed/train_dataset.xlsx',
            'label_column': 'Profile Category'
        },
        'batch_size': 16,
        'shuffle': False
    }

def test_load_data(config):
    # Load dataset via DataLoader
    dataset, num_classes = DataLoader(config).load_data()

    # Read raw data to derive expected feature count
    df = pd.read_excel(config['data']['train_path'], sheet_name=0)
    expected_features = df.shape[1] - 1  # subtract label column

    batch = next(iter(dataset))
    X, y = batch
    assert X.shape[1] == expected_features
    assert y.shape[1] == num_classes

