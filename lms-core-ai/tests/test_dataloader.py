import pytest
import pandas as pd
from ss.lms.core.model.dataloader import DataLoader

@pytest.fixture
def config():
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

    # Read data directly
    df = pd.read_excel(config['data']['train_path'])
    label_col = config['data']['label_column']

    # Ensure label column exists
    assert label_col in df.columns

    # Determine expected feature count
    expected_features = df.select_dtypes(include='number').drop(columns=[label_col]).shape[1]

    # Grab one batch
    batch = next(iter(dataset))
    X, y = batch

    # Assert shapes
    assert X.shape[1] == expected_features, "Mismatch in number of input features"
    assert y.shape[1] == num_classes, "Mismatch in number of label classes"
    assert len(X) <= config['batch_size'], "Batch size exceeded"
