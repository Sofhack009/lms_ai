"""
Base interface for LLM services in the LMS system.
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

class LLMService(ABC):
    """
    Abstract base class for all LLM services in the LMS system.
    This defines the interface that all LLM implementations must follow.
    """
    
    def __init__(self, 
                 model_name: str,
                 config: Optional[Dict[str, Any]] = None,
                 cache_dir: Optional[Union[str, Path]] = None):
        """
        Initialize the LLM service.
        
        Args:
            model_name: Name of the language model to use
            config: Optional configuration dictionary
            cache_dir: Optional directory to cache model artifacts
        """
        self.model_name = model_name
        self.config = config or {}
        self.cache_dir = Path(cache_dir) if cache_dir else Path("dataset/models/llm_cache")
        self.model = None
        self.tokenizer = None
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def load_model(self) -> None:
        """
        Load the language model and tokenizer.
        This should be called before using any other methods.
        """
        pass
    
    @abstractmethod
    def generate_text(self,
                     prompt: str,
                     max_length: Optional[int] = None,
                     temperature: float = 0.7,
                     **kwargs) -> str:
        """
        Generate text using the language model.
        
        Args:
            prompt: Input prompt for text generation
            max_length: Maximum length of generated text
            temperature: Sampling temperature (higher = more random)
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        pass
    
    @abstractmethod
    def generate_embeddings(self,
                          texts: Union[str, List[str]],
                          **kwargs) -> np.ndarray:
        """
        Generate embeddings for input text(s).
        
        Args:
            texts: Input text or list of texts
            **kwargs: Additional embedding parameters
            
        Returns:
            Array of embeddings
        """
        pass
    
    @abstractmethod
    def analyze_sentiment(self,
                         text: str,
                         **kwargs) -> Dict[str, float]:
        """
        Analyze sentiment of input text.
        
        Args:
            text: Input text to analyze
            **kwargs: Additional analysis parameters
            
        Returns:
            Dictionary containing sentiment scores
        """
        pass
    
    @abstractmethod
    def extract_keywords(self,
                        text: str,
                        max_keywords: int = 5,
                        **kwargs) -> List[str]:
        """
        Extract keywords from input text.
        
        Args:
            text: Input text to analyze
            max_keywords: Maximum number of keywords to extract
            **kwargs: Additional extraction parameters
            
        Returns:
            List of extracted keywords
        """
        pass
    
    @abstractmethod
    def summarize_text(self,
                      text: str,
                      max_length: Optional[int] = None,
                      **kwargs) -> str:
        """
        Generate a summary of input text.
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            **kwargs: Additional summarization parameters
            
        Returns:
            Generated summary
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get service metadata.
        
        Returns:
            Dictionary containing service metadata
        """
        return self.metadata
    
    def update_metadata(self, **kwargs) -> None:
        """
        Update service metadata.
        
        Args:
            **kwargs: Key-value pairs to update in metadata
        """
        self.metadata.update(kwargs)
    
    @abstractmethod
    def save(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Save the model and service state.
        
        Args:
            path: Optional path to save the state. If None, uses self.cache_dir
        """
        pass
    
    @abstractmethod
    def load(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Load the model and service state.
        
        Args:
            path: Optional path to load the state from. If None, uses self.cache_dir
        """
        pass 