import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

class FeatureEngineer:
    def __init__(self, degree=2, include_bias=False, interaction_only=False):
        self.degree = degree
        self.include_bias = include_bias
        self.interaction_only = interaction_only
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=degree, 
                                       include_bias=include_bias, 
                                       interaction_only=interaction_only)
        self.pipeline = None  # To be initialized during fit

    def fit(self, X: pd.DataFrame):
        # Create a pipeline that first scales, then generates polynomial/interaction terms
        self.pipeline = Pipeline([
            ("scaler", self.scaler),
            ("poly", self.poly)
        ])
        self.pipeline.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("FeatureEngineer must be fitted before calling transform.")
        return self.pipeline.transform(X)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_feature_names(self, input_features):
        """Return the transformed feature names"""
        if self.pipeline is None:
            raise RuntimeError("FeatureEngineer must be fitted before calling get_feature_names.")
        return self.pipeline.named_steps["poly"].get_feature_names_out(input_features)