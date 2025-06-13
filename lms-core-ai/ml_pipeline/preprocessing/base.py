"""
Base preprocessor interface for data preprocessing pipelines.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
from pathlib import Path

class BasePreprocessor(ABC):
    """
    Abstract base class for all data preprocessors in the LMS system.
    This defines the interface that all preprocessors must implement.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the preprocessor.
        
        Args:
            name: Name of the preprocessor
            config: Optional configuration dictionary
        """
        self.name = name
        self.config = config or {}
        self.fitted = False
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> 'BasePreprocessor':
        """
        Fit the preprocessor to the data.
        
        Args:
            data: Input data to fit the preprocessor
            
        Returns:
            self: Returns self for method chaining
        """
        pass
    
    @abstractmethod
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Transform the data using the fitted preprocessor.
        
        Args:
            data: Input data to transform
            
        Returns:
            Transformed data
        """
        pass
    
    def fit_transform(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Fit the preprocessor and transform the data in one step.
        
        Args:
            data: Input data to fit and transform
            
        Returns:
            Transformed data
        """
        return self.fit(data).transform(data)
    
    @abstractmethod
    def inverse_transform(self, data: np.ndarray) -> Union[pd.DataFrame, np.ndarray]:
        """
        Inverse transform the data back to original space.
        
        Args:
            data: Transformed data to convert back
            
        Returns:
            Data in original space
        """
        pass
    
    @abstractmethod
    def save(self, path: Union[str, Path]) -> None:
        """
        Save the preprocessor state.
        
        Args:
            path: Path to save the preprocessor state
        """
        pass
    
    @abstractmethod
    def load(self, path: Union[str, Path]) -> None:
        """
        Load the preprocessor state.
        
        Args:
            path: Path to load the preprocessor state from
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get preprocessor metadata.
        
        Returns:
            Dictionary containing preprocessor metadata
        """
        return self.metadata
    
    def update_metadata(self, **kwargs) -> None:
        """
        Update preprocessor metadata.
        
        Args:
            **kwargs: Key-value pairs to update in metadata
        """
        self.metadata.update(kwargs)
    
    def is_fitted(self) -> bool:
        """
        Check if the preprocessor has been fitted.
        
        Returns:
            True if the preprocessor has been fitted, False otherwise
        """
        return self.fitted
    
    def validate_fitted(self) -> None:
        """
        Validate that the preprocessor has been fitted.
        
        Raises:
            RuntimeError: If the preprocessor has not been fitted
        """
        if not self.fitted:
            raise RuntimeError(f"Preprocessor {self.name} has not been fitted yet.") 