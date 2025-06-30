import pandas as pd

def load_and_preprocess_data(path: str):
    """
    Load Excel file and return feature matrix X and labels y.
    Assumes columns: ['Student', 'C1', 'C2', 'C3', 'C4', 'C5', 'Weighted Score', 'Profile Category']
    """
    df = pd.read_excel(path)
    
    feature_cols = ["C1", "C2", "C3", "C4", "C5"]
    target_col = "Profile Category"

    if not all(col in df.columns for col in feature_cols + [target_col]):
        raise ValueError("Missing required columns in the dataset")

    X = df[feature_cols]
    y = df[target_col]

    return X, y
