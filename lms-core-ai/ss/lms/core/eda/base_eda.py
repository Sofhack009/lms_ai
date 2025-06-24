"""
Exploratory Data Analysis (EDA) Module
by : @anushka
"""

import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from typing import Optional
import os

# Logging Configuration
logging.basicConfig(level=logging.INFO)

class BaseEDA:
    """
    BaseEDA handles standard EDA operations including basic info, 
    class distribution, missing values, correlation matrix, and word cloud generation.
    """
    def __init__(self, dataframe: pd.DataFrame, text_column: Optional[str] = None, label_column: Optional[str] = None):
        self.df = dataframe
        self.text_column = text_column
        self.label_column = label_column

    def get_basic_info(self, return_dict: bool = False) -> Optional[dict]:
        info = {
            "shape": self.df.shape,
            "columns": self.df.columns.tolist(),
            "dtypes": self.df.dtypes.to_string(),
            "missing_values": self.df.isnull().sum().to_string(),
            "statistical_summary": self.df.describe(include='all').to_string()
        }
        
        if return_dict:
            return info
        
        logging.info(f"Shape of DataFrame: {info['shape']}")
        logging.info(f"Column Names: {info['columns']}")
        logging.info(f"Data Types:\n{info['dtypes']}")
        logging.info(f"Missing Values:\n{info['missing_values']}")
        logging.info(f"Statistical Summary:\n{info['statistical_summary']}")
        return None

    def plot_class_distribution(self) -> None:
        if self.label_column:
            plt.figure(figsize=(8, 5))
            sns.countplot(x=self.label_column, data=self.df)
            plt.title("Class Distribution")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        else:
            logging.warning("Label column not specified.")

    def generate_wordcloud(self) -> None:
        if self.text_column:
            text_data = ' '.join(self.df[self.text_column].dropna().astype(str))
            wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_data)
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis("off")
            plt.title(f"Word Cloud for {self.text_column}")
            plt.tight_layout()
            plt.show()
        else:
            logging.info("Skipped: No text column provided.")

    def plot_missing_values(self) -> None:
        plt.figure(figsize=(10, 6))
        sns.heatmap(self.df.isnull(), cbar=False, cmap='viridis')
        plt.title('Missing Values Heatmap')
        plt.tight_layout()
        plt.show()

    def plot_correlation_matrix(self) -> None:
        numeric_df = self.df.select_dtypes(include='number')
        corr = numeric_df.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Feature Correlation Matrix")
        plt.tight_layout()
        plt.show() 