"""
Base model interface for all ML models in the LMS system.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
from pathlib import Path

class BaseModel(ABC):
    """
    Abstract base class for all ML models in the LMS system.
    This defines the interface that all models must implement.
    """
    
    def __init__(self, model_name: str, model_dir: Optional[Union[str, Path]] = None):
        """
        Initialize the base model.
        
        Args:
            model_name: Name of the model
            model_dir: Directory to save/load model artifacts
        """
        self.model_name = model_name
        self.model_dir = Path(model_dir) if model_dir else Path("dataset/models")
        self.model = None
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def preprocess(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Preprocess the input data.
        
        Args:
            data: Input data to preprocess
            
        Returns:
            Preprocessed data ready for model input
        """
        pass
    
    @abstractmethod
    def train(self, 
             X: Union[pd.DataFrame, np.ndarray],
             y: Union[pd.Series, np.ndarray],
             **kwargs) -> Dict[str, float]:
        """
        Train the model.
        
        Args:
            X: Training features
            y: Training labels
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training metrics
        """
        pass
    
    @abstractmethod
    def predict(self, 
               X: Union[pd.DataFrame, np.ndarray],
               **kwargs) -> np.ndarray:
        """
        Make predictions using the model.
        
        Args:
            X: Input features
            **kwargs: Additional prediction parameters
            
        Returns:
            Model predictions
        """
        pass
    
    @abstractmethod
    def evaluate(self,
                X: Union[pd.DataFrame, np.ndarray],
                y: Union[pd.Series, np.ndarray],
                **kwargs) -> Dict[str, float]:
        """
        Evaluate the model performance.
        
        Args:
            X: Test features
            y: True labels
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        pass
    
    @abstractmethod
    def save(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Save the model and its artifacts.
        
        Args:
            path: Optional path to save the model. If None, uses self.model_dir
        """
        pass
    
    @abstractmethod
    def load(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Load the model and its artifacts.
        
        Args:
            path: Optional path to load the model from. If None, uses self.model_dir
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get model metadata.
        
        Returns:
            Dictionary containing model metadata
        """
        return self.metadata
    
    def update_metadata(self, **kwargs) -> None:
        """
        Update model metadata.
        
        Args:
            **kwargs: Key-value pairs to update in metadata
        """
        self.metadata.update(kwargs) 