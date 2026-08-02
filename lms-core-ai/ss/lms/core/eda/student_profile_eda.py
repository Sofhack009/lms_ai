"""
Student Response EDA Module
Inherits from BaseEDA and provides specialized analysis for student response data
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import logging
from typing import Optional, Dict, List, Tuple, Any
from ss.lms.core.eda.base_eda import BaseEDA

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StudentResponseEDA(BaseEDA):
    """
    StudentResponseEDA class for analyzing student response data with weighted scoring
    and comprehensive EDA functionality.
    """
    
    def __init__(self, raw_data_path: str, processed_data_path: str):
        """
        Initialize StudentResponseEDA with file paths and load data.
        
        Args:
            raw_data_path (str): Path to raw student response Excel file
            processed_data_path (str): Path to save processed weighted scores
        """
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        self.raw_df: Optional[pd.DataFrame] = None
        self.processed_df: Optional[pd.DataFrame] = None
        self.category_scores: Dict[str, Any] = {}
        self.student_profiles: Dict[str, Any] = {}
        
        # Load and process data
        self._load_and_process_data()
    
    def _load_and_process_data(self):
        """Loads and processes the data, preparing it for analysis."""
        self._load_raw_data()
        self._process_weighted_scores()
        
        if self.processed_df is not None:
            super().__init__(self.processed_df, label_column='Student_Profile')
        else:
            # Handle case where processed_df is still None
            # For example, by initializing with an empty DataFrame
            super().__init__(pd.DataFrame(), label_column='Student_Profile')
            logger.warning("Initialized with an empty DataFrame as processed data was not generated.")
    
    def _load_raw_data(self) -> None:
        """Load raw student response data from Excel file."""
        try:
            # Try multi-level header first
            try:
                self.raw_df = pd.read_excel(self.raw_data_path, header=[0, 1])
            except (ValueError, TypeError):
                self.raw_df = pd.read_excel(self.raw_data_path)
            
            # Remove unnamed columns if multi-index
            if isinstance(self.raw_df.columns, pd.MultiIndex):
                good_cols = ~self.raw_df.columns.get_level_values(0).str.contains('^Unnamed', na=False)
                self.raw_df = self.raw_df.loc[:, good_cols]
            
            if self.raw_df is not None:
                logger.info(f"Raw data loaded: {self.raw_df.shape}")
            
        except Exception as e:
            logger.error(f"Error loading raw data: {e}")
            raise
    
    def _process_weighted_scores(self) -> None:
        """Process raw data to calculate weighted scores for each student."""
        if self.raw_df is None:
            logger.error("Raw data not loaded, cannot process weighted scores.")
            return

        result_data = []
        
        if isinstance(self.raw_df.columns, pd.MultiIndex):
            main_categories = self.raw_df.columns.get_level_values(0).unique().tolist()
            # Filter out potential non-string category names if necessary
            main_categories = [cat for cat in main_categories if isinstance(cat, str)]
            
            for idx, student_row in self.raw_df.iterrows():
                student_result: Dict[str, Any] = {'Student_ID': idx}
                
                for cat in main_categories:
                    if cat not in student_row: continue
                    sub_cols = [col for col in self.raw_df.columns if col[0] == cat]
                    if not sub_cols:
                        student_result[f'{cat}_WeightedScore'] = 0
                        continue
                    
                    sub_values = student_row[sub_cols]
                    sub_sum = sub_values.sum()
                    n_sub = len(sub_cols)
                    total_possible = n_sub * 4
                    percentage = (sub_sum / total_possible) * 100 if total_possible > 0 else 0
                    weighted = min(round(percentage / 10), 10)
                    student_result[f'{cat}_WeightedScore'] = weighted
                
                # Calculate total score and assign profile
                total_score = sum(student_result.get(f'{cat}_WeightedScore', 0) for cat in main_categories)
                student_result['Student_Profile'] = self._assign_profile(total_score)
                student_result['Total_Score'] = total_score
                
                result_data.append(student_result)
        else:
            for idx, student_row in self.raw_df.iterrows():
                student_result = {'Student_ID': idx}
                
                for col in self.raw_df.columns:
                    sub_sum = student_row[col]
                    percentage = (sub_sum / 4) * 100
                    weighted = min(round(float(percentage) / 10), 10)
                    student_result[f'{col}_WeightedScore'] = weighted
                
                total_score = sum(student_result.get(f'{col}_WeightedScore', 0) for col in self.raw_df.columns)
                student_result['Student_Profile'] = self._assign_profile(total_score)
                student_result['Total_Score'] = total_score
                
                result_data.append(student_result)
        
        self.processed_df = pd.DataFrame(result_data)
        self._save_processed_data()
        logger.info(f"Processed data created: {self.processed_df.shape}")
    
    def _assign_profile(self, total_score: float) -> str:
        """Assign student profile based on total score."""
        if total_score > 35:
            return 'A'
        elif total_score >= 25:
            return 'B'
        elif total_score >= 15:
            return 'C'
        else:
            return 'D'
    
    def _save_processed_data(self) -> None:
        """Save processed data to Excel file."""
        if self.processed_df is None:
            return
        try:
            os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
            self.processed_df.to_excel(self.processed_data_path, index=False)
            logger.info(f"Processed data saved to {self.processed_data_path}")
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")
            raise
    
    def get_student_profile_distribution(self) -> pd.Series:
        """Get distribution of student profiles."""
        if self.processed_df is None:
            return pd.Series(dtype='int64')
        return self.processed_df['Student_Profile'].value_counts()
    
    def get_category_statistics(self) -> Optional[Dict[str, Any]]:
        """Get detailed statistics for each category and return as a dictionary."""
        if self.processed_df is None:
            return None
            
        category_cols = [col for col in self.processed_df.columns if col.endswith('_WeightedScore')]
        stats_df = self.processed_df[category_cols].describe()

        # Add additional statistics
        stats_df.loc['median'] = self.processed_df[category_cols].median()
        stats_df.loc['skewness'] = self.processed_df[category_cols].skew()
        stats_df.loc['kurtosis'] = self.processed_df[category_cols].kurtosis()

        return stats_df.to_dict()
    
    def run_and_get_stats(self) -> Optional[Dict[str, Any]]:
        """
        Public method to run the entire EDA process and get statistical results.
        This is intended to be called from an API endpoint.
        """
        logger.info("Starting EDA process...")
        self._load_and_process_data()
        
        if self.processed_df is None:
            logger.error("Failed to process data. Cannot generate statistics.")
            return None

        logger.info("Generating statistical report...")
        
        stats = self.get_category_statistics()
        
        if stats is None:
            return None

        # Basic info from parent class
        basic_info = self.get_basic_info(return_dict=True)

        # Student-specific analysis
        profile_distribution = self.get_student_profile_distribution().to_dict()

        report = {
            "basic_info": basic_info,
            "student_profile_analysis": {
                "total_students": len(self.processed_df),
                "profile_distribution": profile_distribution
            },
            "category_statistics": stats
        }
        
        logger.info("Statistical report completed!")
        return report 