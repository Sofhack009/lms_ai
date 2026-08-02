# backend/core/trainer.py

import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class Trainer:
    def __init__(self):
        self.model = LogisticRegression()

    def train(self, df: pd.DataFrame) -> float:
        # Dummy logic: expects 'features' and 'target' in df
        if 'target' not in df.columns:
            raise ValueError("Missing 'target' column in dataset.")
        
        X = df.drop('target', axis=1)
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        return accuracy

    def save_model(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
