# -*- coding: utf-8 -*-
"""eda_utils.ipynb

#Student Dataset EDA
# EDA Notebook - All-in-One
# by: @anushka
This notebook uses `eda_utils.py` to perform EDA on the cleaned student dataset.
"""
# import pandas as pd

# import os
# print(os.path.exists('../dataset/raw/Processed_Student_Scoress.xlsx'))

# # Load the Excel file
# df = pd.read_excel('../dataset/raw/Processed_Student_Scoress.xlsx', header=1)
# # Preview the first few rows

# df_raw = pd.read_excel('../dataset/raw/Processed_Student_Scoress.xlsx', header=[0, 1])

# # # ── 2. KEEP ONLY TRUE TOP‑LEVEL CATEGORY GROUPS ───────────────────────────────
# # #    Many columns have top‑level name 'Unnamed: …'.  Drop those.
# good_cols = ~df_raw.columns.get_level_values(0).str.contains('^Unnamed', na=False)
# df_raw = df_raw.loc[:, good_cols]
# print('----------------')
# print(df_raw.head(1))
# # # # ── 3. FLATTEN THE 2‑LEVEL COLUMN INDEX FOR EASIER HANDLING ───────────────────
# # # #    The result will look like  'Cognitive Ability | Q1. Academic Strengths …'
# # df_raw.columns = [' | '.join(col).strip() for col in df_raw.columns]

# # # # ── 4. IDENTIFY THE FIVE BIG CATEGORIES AUTOMATICALLY ─────────────────────────
# # # #    Grab the unique top‑level parts (everything before ' | ') and map to C1‑C5
# # top_levels = pd.Series(df_raw.columns).str.split(' \| ', n=1).str[0]
# # unique_categories = top_levels.unique()[:5]          # first five distinct groups
# # mapping = dict(zip(['C1', 'C2', 'C3', 'C4', 'C5'], unique_categories))

# # # # ── 5. BUILD RESULT DATAFRAME AND COMPUTE SCORES (scaled to 10, rounded up) ──
# # result = pd.DataFrame()
# # result['Student'] = df_raw.iloc[:, 0]  # first real column is Student

# # for label, group_name in mapping.items():
# #     cols = [c for c in df_raw.columns if c.startswith(group_name + ' | ')]
# #     n_q = len(cols)

# #     # STEP 1: Compute average score (already out of 4 per question)
# #     avg_score = df_raw[cols].fillna(0).mean(axis=1)

# #     # STEP 2: Scale to out of 10 and round up
# #     scaled_score = avg_score * 2.5
# #     result[label] = np.ceil(scaled_score).clip(upper=10).astype(int)


# # # ── 6. DUPLICATE ROWS (no random changes) UNTIL WE HAVE 1000 ──────────────────
# # if len(result) < 1000:
# #     reps = (1000 + len(result) - 1) // len(result)          # smallest repeat ct
# #     result = pd.concat([result] * reps, ignore_index=True).iloc[:1000].copy()
# #     result['Student'] = [f"S{i+1}" for i in range(1000)]    # tidy IDs

# # # ── 7. INSPECT THE OUTPUT ─────────────────────────────────────────────────────
# # print(result.head(10))
# # print("\nfinal row count:", len(result))

# # df = result
# # df.head(5)

# # import pandas as pd
# # import numpy as np

# # # ── 1. READ EXCEL WITH A 2‑LEVEL HEADER ────────────────────────────────────────
# # df_raw = pd.read_excel('Stundent_Response_Sheet.xlsx', header=[0, 1])

# # # ── 2. KEEP ONLY VALID TOP-LEVEL COLUMNS ───────────────────────────────────────
# # good_cols = ~df_raw.columns.get_level_values(0).str.contains('^Unnamed', na=False)
# # df_raw = df_raw.loc[:, good_cols]

# # # ── 3. FLATTEN COLUMN HEADERS FOR SIMPLER ACCESS ──────────────────────────────
# # df_raw.columns = [' | '.join(col).strip() for col in df_raw.columns]

# # # ── 4. IDENTIFY CATEGORY GROUPINGS (C1–C5) ─────────────────────────────────────
# # top_levels = pd.Series(df_raw.columns).str.split(' \| ', n=1).str[0]
# # unique_categories = top_levels.unique()[:5]
# # mapping = dict(zip(['C1', 'C2', 'C3', 'C4', 'C5'], unique_categories))

# # # ── 5. COMPUTE CATEGORY SCORES (SCALED TO 10, ROUNDED UP) ─────────────────────
# # result = pd.DataFrame()
# # result['Student'] = df_raw.iloc[:, 0]  # Assume first column is Student name or ID

# # for label, group_name in mapping.items():
# #     cols = [c for c in df_raw.columns if c.startswith(group_name + ' | ')]
# #     n_q = len(cols)
# #     avg_score = df_raw[cols].fillna(0).mean(axis=1)           # out of 4
# #     scaled_score = avg_score * 2.5                            # convert to 10
# #     result[label] = np.ceil(scaled_score).clip(upper=10).astype(int)

# # # ── 6. DUPLICATE TO 1000 ROWS IF NEEDED ────────────────────────────────────────
# # if len(result) < 1000:
# #     reps = (1000 + len(result) - 1) // len(result)
# #     result = pd.concat([result] * reps, ignore_index=True).iloc[:1000].copy()
# #     result['Student'] = [f"S{i+1}" for i in range(1000)]

# # # ── 7. ADD WEIGHTED SCORE AND PROFILE CATEGORY ─────────────────────────────────
# # result["Weighted Score"] = result[["C1", "C2", "C3", "C4", "C5"]].mean(axis=1).round().astype(int)

# # def categorize(score):
# #     if score <= 3:
# #         return "Needs Improvement"
# #     elif score <= 6:
# #         return "Developing"
# #     elif score <= 8:
# #         return "Proficient"
# #     else:
# #         return "Advanced"

# # result["Profile Category"] = result["Weighted Score"].apply(categorize)

# # # ── 8. PRINT OUTPUT FOR INSPECTION ─────────────────────────────────────────────
# # print(result.head(10))
# # print("\nTotal rows:", len(result))

# # # Save to Excel in the current Colab environment
# # result.to_excel("Processed_Student_Scores.xlsx", index=False)
# # from sklearn.model_selection import train_test_split

# # # Split into 75% train and 25% test
# # train_df, test_df = train_test_split(result, test_size=0.25, random_state=42)

# # # Optional: Save both to Excel files
# # train_df.to_excel("Train_Student_Scores.xlsx", index=False)
# # test_df.to_excel("Test_Student_Scores.xlsx", index=False)

# # # Print shape for verification
# # print("Train size:", train_df.shape)
# # print("Test size:", test_df.shape)

# # from sklearn.model_selection import train_test_split
# # from google.colab import files
# # import pandas as pd

# # # Split the data (assuming `result` already exists)
# # train_df, test_df = train_test_split(result, test_size=0.25, random_state=42)

# # # Save both datasets to Excel files
# # train_df.to_excel("Train_Student_Scores.xlsx", index=False)
# # test_df.to_excel("Test_Student_Scores.xlsx", index=False)

# # # Download both files
# # files.download("Train_Student_Scores.xlsx")
# # files.download("Test_Student_Scores.xlsx")

# # import logging
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# # from wordcloud import WordCloud
# # from typing import Optional
# # from google.colab import files

# # # Logging Configuration
# # logging.basicConfig(level=logging.INFO)

# # # BaseEDA Class Definition
# # class BaseEDA:
# #     def __init__(self, dataframe: pd.DataFrame, text_column: Optional[str] = None, label_column: Optional[str] = None):
# #         self.df = dataframe
# #         self.text_column = text_column
# #         self.label_column = label_column

# #     def clean_data(self, strategy='drop', fill_value=None):
# #         if strategy == 'drop':
# #             self.df.dropna(inplace=True)
# #             logging.info("Dropped rows with missing values.")
# #         elif strategy == 'fill':
# #             self.df.fillna(fill_value, inplace=True)
# #             logging.info(f"Filled missing values with {fill_value}.")
# #         else:
# #             logging.warning("Invalid strategy. Choose 'drop' or 'fill'.")

# #     def get_basic_info(self):
# #         logging.info(f"Shape of DataFrame: {self.df.shape}")
# #         logging.info(f"Column Names: {self.df.columns.tolist()}")
# #         logging.info(f"Data Types:\n{self.df.dtypes}")
# #         logging.info(f"Missing Values:\n{self.df.isnull().sum()}")
# #         logging.info(f"Statistical Summary:\n{self.df.describe(include='all')}")

# #     def plot_class_distribution(self):
# #         if self.label_column:
# #             plt.figure(figsize=(8, 5))
# #             sns.countplot(x=self.label_column, data=self.df)
# #             plt.title("Class Distribution")
# #             plt.xticks(rotation=45)
# #             plt.tight_layout()
# #             plt.show()
# #         else:
# #             logging.warning("Label column not specified.")

# #     def generate_wordcloud(self):
# #         if self.text_column:
# #             text_data = ' '.join(self.df[self.text_column].dropna().astype(str))
# #             wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_data)
# #             plt.figure(figsize=(10, 5))
# #             plt.imshow(wordcloud, interpolation='bilinear')
# #             plt.axis("off")
# #             plt.title(f"Word Cloud for {self.text_column}")
# #             plt.tight_layout()
# #             plt.show()
# #         else:
# #             logging.info("Skipped: No text column provided.")

# #     def plot_missing_values(self):
# #         plt.figure(figsize=(10, 6))
# #         sns.heatmap(self.df.isnull(), cbar=False, cmap='viridis')
# #         plt.title('Missing Values Heatmap')
# #         plt.tight_layout()
# #         plt.show()

# #     def plot_correlation_matrix(self):
# #         numeric_df = self.df.select_dtypes(include='number')
# #         corr = numeric_df.corr()
# #         plt.figure(figsize=(10, 8))
# #         sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
# #         plt.title("Feature Correlation Matrix")
# #         plt.tight_layout()
# #         plt.show()



# # # Run EDA
# # eda = BaseEDA(df, label_column='Profile Category')  # Update label_column if needed
# # eda.clean_data(strategy='drop')  # Or 'fill', fill_value=0
# # eda.get_basic_info()
# # eda.plot_class_distribution()
# # eda.plot_missing_values()
# # eda.plot_correlation_matrix()

