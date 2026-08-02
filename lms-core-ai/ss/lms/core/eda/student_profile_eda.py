"""
Student Response EDA Module

Inherits from BaseEDA to support domain-specific analysis for student responses:
- Weighted scoring based on multi-level Excel categories
- Score-to-profile mapping (A/B/C/D)
- Structured EDA with export support
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from ss.lms.core.eda.base_eda import BaseEDA

# Logger
logger = logging.getLogger(__name__)

class StudentResponseEDA(BaseEDA):
    def __init__(self, raw_data_path: str, processed_data_path: str):
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        self.raw_df: Optional[pd.DataFrame] = None
        self.processed_df: Optional[pd.DataFrame] = None

        self._load_and_process_data()

    def _load_and_process_data(self):
        self._load_raw_data()
        self._process_weighted_scores()
        df_to_use = self.processed_df if self.processed_df is not None else pd.DataFrame()
        super().__init__(df_to_use, label_column='Student_Profile')
        if self.processed_df is None:
            logger.warning("Initialized with an empty DataFrame.")

    def _load_raw_data(self) -> None:
        try:
            try:
                self.raw_df = pd.read_excel(self.raw_data_path, header=[0, 1])
            except (ValueError, TypeError):
                self.raw_df = pd.read_excel(self.raw_data_path)

            if isinstance(self.raw_df.columns, pd.MultiIndex):
                good_cols = ~self.raw_df.columns.get_level_values(0).str.contains('^Unnamed', na=False)
                self.raw_df = self.raw_df.loc[:, good_cols]

            logger.info(f"Raw data loaded: {self.raw_df.shape}")
        except Exception as e:
            logger.error(f"Error loading raw data: {e}")
            raise

    def _process_weighted_scores(self) -> None:
        if self.raw_df is None:
            logger.error("Raw data not loaded.")
            return

        result_data = []
        if isinstance(self.raw_df.columns, pd.MultiIndex):
            main_categories = [cat for cat in self.raw_df.columns.get_level_values(0).unique() if isinstance(cat, str)]

            for idx, student_row in self.raw_df.iterrows():
                student_result: Dict[str, Any] = {'Student_ID': idx}
                for cat in main_categories:
                    sub_cols = [col for col in self.raw_df.columns if col[0] == cat]
                    sub_values = student_row[sub_cols] if sub_cols else pd.Series(dtype=float)
                    sub_sum = sub_values.sum() if len(sub_cols) else 0
                    total_possible = len(sub_cols) * 4
                    percentage = (sub_sum / total_possible) * 100 if total_possible > 0 else 0
                    student_result[f'{cat}_WeightedScore'] = min(round(percentage / 10), 10)
                total = sum(student_result.get(f'{cat}_WeightedScore', 0) for cat in main_categories)
                student_result['Total_Score'] = total
                student_result['Student_Profile'] = self._assign_profile(total)
                result_data.append(student_result)
        else:
            for idx, student_row in self.raw_df.iterrows():
                student_result = {'Student_ID': idx}
                for col in self.raw_df.columns:
                    sub_sum = student_row[col]
                    percentage = (sub_sum / 4) * 100
                    student_result[f'{col}_WeightedScore'] = min(round(percentage / 10), 10)
                total = sum(student_result.get(f'{col}_WeightedScore', 0) for col in self.raw_df.columns)
                student_result['Total_Score'] = total
                student_result['Student_Profile'] = self._assign_profile(total)
                result_data.append(student_result)

        self.processed_df = pd.DataFrame(result_data)
        self._save_processed_data()
        logger.info(f"Processed data created: {self.processed_df.shape}")

    def _assign_profile(self, total_score: float) -> str:
        if total_score > 35: return 'A'
        if total_score >= 25: return 'B'
        if total_score >= 15: return 'C'
        return 'D'

    def _save_processed_data(self) -> None:
        if self.processed_df is None:
            return
        try:
            os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
            self.processed_df.to_excel(self.processed_data_path, index=False)
            logger.info(f"Processed data saved to {self.processed_data_path}")
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")

    def get_student_profile_distribution(self) -> pd.Series:
        if self.processed_df is None:
            return pd.Series(dtype='int64')
        return self.processed_df['Student_Profile'].value_counts()

    def get_category_statistics(self) -> Optional[Dict[str, Any]]:
        if self.processed_df is None:
            return None
        cols = [c for c in self.processed_df.columns if c.endswith('_WeightedScore')]
        stats_df = self.processed_df[cols].describe()
        stats_df.loc['median'] = self.processed_df[cols].median()
        stats_df.loc['skewness'] = self.processed_df[cols].skew()
        stats_df.loc['kurtosis'] = self.processed_df[cols].kurtosis()
        return {
            str(k): {str(sub_k): float(v) for sub_k, v in sub_v.items()}
            for k, sub_v in stats_df.to_dict().items()
        }

    def run_and_get_stats(self) -> Optional[Dict[str, Any]]:
        logger.info("Starting EDA process...")
        self._load_and_process_data()
        if self.processed_df is None:
            logger.error("Failed to process data. Cannot generate stats.")
            return None

        report = {
            "basic_info": self.get_basic_info(return_dict=True),
            "student_profile_analysis": {
                "total_students": len(self.processed_df),
                "profile_distribution": self.get_student_profile_distribution().to_dict()
            },
            "category_statistics": self.get_category_statistics()
        }
        logger.info("Statistical report completed.")
        return report
