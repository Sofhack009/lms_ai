import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import List, Optional
import joblib
import logging

logger = logging.getLogger(__name__)

class PreprocessService:
    """
    PreprocessService handles feature transformation, encoding, and scaling
    for incoming prediction requests in a consistent, reusable pipeline.
    """

    def __init__(self, numerical_features: List[str], categorical_features: List[str], 
                 scaler_path: Optional[str] = None, encoder_path: Optional[str] = None):
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.scaler_path = scaler_path
        self.encoder_path = encoder_path
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self) -> Pipeline:
        try:
            num_transformer = StandardScaler()
            cat_transformer = OneHotEncoder(handle_unknown='ignore')

            preprocessor = ColumnTransformer(
                transformers=[
                    ('num', num_transformer, self.numerical_features),
                    ('cat', cat_transformer, self.categorical_features)
                ]
            )

            pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
            logger.debug("Preprocessing pipeline successfully built.")
            return pipeline
        except Exception as e:
            logger.error(f"Error building preprocessing pipeline: {e}")
            raise

    def fit(self, df: pd.DataFrame):
        try:
            self.pipeline.fit(df)
            logger.info("Preprocessing pipeline fitted to training data.")
        except Exception as e:
            logger.error(f"Error fitting preprocessing pipeline: {e}")
            raise

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        try:
            transformed = self.pipeline.transform(df)
            logger.debug("Data transformed using preprocessing pipeline.")
            return transformed
        except Exception as e:
            logger.error(f"Error transforming data: {e}")
            raise

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        try:
            transformed = self.pipeline.fit_transform(df)
            logger.info("Data fitted and transformed using preprocessing pipeline.")
            return transformed
        except Exception as e:
            logger.error(f"Error in fit_transform: {e}")
            raise

    def save(self, path: str):
        try:
            joblib.dump(self.pipeline, path)
            logger.info(f"Preprocessing pipeline saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save preprocessing pipeline: {e}")
            raise

    def load(self, path: str):
        try:
            self.pipeline = joblib.load(path)
            logger.info(f"Preprocessing pipeline loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load preprocessing pipeline: {e}")
            raise
