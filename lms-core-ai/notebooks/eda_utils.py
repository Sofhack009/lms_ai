# EDA Notebook - All-in-One
# by: @anushka

import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from typing import Optional
from google.colab import files

# Logging Configuration
logging.basicConfig(level=logging.INFO)

# BaseEDA Class Definition
class BaseEDA:
    def __init__(self, dataframe: pd.DataFrame, text_column: Optional[str] = None, label_column: Optional[str] = None):
        self.df = dataframe
        self.text_column = text_column
        self.label_column = label_column

    def clean_data(self, strategy='drop', fill_value=None):
        if strategy == 'drop':
            self.df.dropna(inplace=True)
            logging.info("Dropped rows with missing values.")
        elif strategy == 'fill':
            self.df.fillna(fill_value, inplace=True)
            logging.info(f"Filled missing values with {fill_value}.")
        else:
            logging.warning("Invalid strategy. Choose 'drop' or 'fill'.")

    def get_basic_info(self):
        logging.info(f"Shape of DataFrame: {self.df.shape}")
        logging.info(f"Column Names: {self.df.columns.tolist()}")
        logging.info(f"Data Types:\n{self.df.dtypes}")
        logging.info(f"Missing Values:\n{self.df.isnull().sum()}")
        logging.info(f"Statistical Summary:\n{self.df.describe(include='all')}")

    def plot_class_distribution(self):
        if self.label_column:
            plt.figure(figsize=(8, 5))
            sns.countplot(x=self.label_column, data=self.df)
            plt.title("Class Distribution")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        else:
            logging.warning("Label column not specified.")

    def generate_wordcloud(self):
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

    def plot_missing_values(self):
        plt.figure(figsize=(10, 6))
        sns.heatmap(self.df.isnull(), cbar=False, cmap='viridis')
        plt.title('Missing Values Heatmap')
        plt.tight_layout()
        plt.show()

    def plot_correlation_matrix(self):
        numeric_df = self.df.select_dtypes(include='number')
        corr = numeric_df.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Feature Correlation Matrix")
        plt.tight_layout()
        plt.show()

# Upload your dataset (e.g. CSV)
#uploaded = files.upload()

# Load it into DataFrame
#df = pd.read_csv(next(iter(uploaded)))

# Run EDA
eda = BaseEDA(df, label_column='Profile Category')  # Update label_column if needed
eda.clean_data(strategy='drop')  # Or 'fill', fill_value=0
eda.get_basic_info()
eda.plot_class_distribution()
eda.plot_missing_values()
eda.plot_correlation_matrix()
