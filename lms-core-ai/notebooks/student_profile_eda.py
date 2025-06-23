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
from typing import Optional, Dict, List, Tuple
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
        self.raw_df = None
        self.processed_df = None
        self.category_scores = {}
        self.student_profiles = {}
        
        # Load and process data
        self._load_raw_data()
        self._process_weighted_scores()
        
        # Initialize parent class with processed data
        super().__init__(self.processed_df, label_column='Student_Profile')
    
    def _load_raw_data(self) -> None:
        """Load raw student response data from Excel file."""
        try:
            # Try multi-level header first
            try:
                self.raw_df = pd.read_excel(self.raw_data_path, header=[0, 1])
            except ValueError:
                self.raw_df = pd.read_excel(self.raw_data_path)
            
            # Remove unnamed columns if multi-index
            if isinstance(self.raw_df.columns, pd.MultiIndex):
                good_cols = ~self.raw_df.columns.get_level_values(0).str.contains('^Unnamed', na=False)
                self.raw_df = self.raw_df.loc[:, good_cols]
            
            logger.info(f"Raw data loaded: {self.raw_df.shape}")
            
        except Exception as e:
            logger.error(f"Error loading raw data: {e}")
            raise
    
    def _process_weighted_scores(self) -> None:
        """Process raw data to calculate weighted scores for each student."""
        result_data = []
        
        if isinstance(self.raw_df.columns, pd.MultiIndex):
            main_categories = self.raw_df.columns.get_level_values(0).unique()
            
            for idx, student_row in self.raw_df.iterrows():
                student_result = {'Student_ID': idx}
                
                for cat in main_categories:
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
                total_score = sum([student_result[f'{cat}_WeightedScore'] for cat in main_categories])
                student_result['Student_Profile'] = self._assign_profile(total_score)
                student_result['Total_Score'] = total_score
                
                result_data.append(student_result)
        else:
            for idx, student_row in self.raw_df.iterrows():
                student_result = {'Student_ID': idx}
                
                for col in self.raw_df.columns:
                    sub_sum = student_row[col]
                    percentage = (sub_sum / 4) * 100
                    weighted = min(round(percentage / 10), 10)
                    student_result[f'{col}_WeightedScore'] = weighted
                
                total_score = sum([student_result[f'{col}_WeightedScore'] for col in self.raw_df.columns])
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
        try:
            os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
            self.processed_df.to_excel(self.processed_data_path, index=False)
            logger.info(f"Processed data saved to {self.processed_data_path}")
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")
            raise
    
    def get_student_profile_distribution(self) -> pd.Series:
        """Get distribution of student profiles."""
        return self.processed_df['Student_Profile'].value_counts()
    
    def plot_student_profile_distribution(self) -> None:
        """Plot distribution of student profiles."""
        plt.figure(figsize=(10, 6))
        profile_counts = self.get_student_profile_distribution()
        
        colors = ['#2E8B57', '#4682B4', '#DAA520', '#DC143C']  # Green, Blue, Gold, Red
        bars = plt.bar(profile_counts.index, profile_counts.values, color=colors)
        
        # Add value labels on bars
        for bar, count in zip(bars, profile_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.title('Student Profile Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Profile Grade', fontsize=12)
        plt.ylabel('Number of Students', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_category_performance(self) -> None:
        """Plot performance across different categories."""
        # Get category columns
        category_cols = [col for col in self.processed_df.columns if col.endswith('_WeightedScore')]
        
        plt.figure(figsize=(12, 8))
        
        # Create box plot for each category
        category_data = [self.processed_df[col] for col in category_cols]
        category_names = [col.replace('_WeightedScore', '') for col in category_cols]
        
        box_plot = plt.boxplot(category_data, labels=category_names, patch_artist=True)
        
        # Color the boxes
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink']
        for patch, color in zip(box_plot['boxes'], colors[:len(category_names)]):
            patch.set_facecolor(color)
        
        plt.title('Category Performance Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Categories', fontsize=12)
        plt.ylabel('Weighted Score (1-10)', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    def plot_total_score_distribution(self) -> None:
        """Plot distribution of total scores."""
        plt.figure(figsize=(12, 6))
        
        # Create histogram with KDE
        plt.subplot(1, 2, 1)
        plt.hist(self.processed_df['Total_Score'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Total Score Distribution (Histogram)', fontsize=14, fontweight='bold')
        plt.xlabel('Total Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(alpha=0.3)
        
        # Create box plot
        plt.subplot(1, 2, 2)
        plt.boxplot(self.processed_df['Total_Score'], patch_artist=True, 
                   boxprops=dict(facecolor='lightgreen'))
        plt.title('Total Score Distribution (Box Plot)', fontsize=14, fontweight='bold')
        plt.ylabel('Total Score', fontsize=12)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_category_correlation(self) -> None:
        """Plot correlation matrix for category scores."""
        category_cols = [col for col in self.processed_df.columns if col.endswith('_WeightedScore')]
        correlation_df = self.processed_df[category_cols].corr()
        
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(correlation_df, dtype=bool))
        sns.heatmap(correlation_df, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5)
        plt.title('Category Score Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def get_category_statistics(self) -> pd.DataFrame:
        """Get detailed statistics for each category."""
        category_cols = [col for col in self.processed_df.columns if col.endswith('_WeightedScore')]
        stats_df = self.processed_df[category_cols].describe()
        
        # Add additional statistics
        stats_df.loc['median'] = self.processed_df[category_cols].median()
        stats_df.loc['skewness'] = self.processed_df[category_cols].skew()
        stats_df.loc['kurtosis'] = self.processed_df[category_cols].kurtosis()
        
        return stats_df
    
    def plot_profile_by_category(self) -> None:
        """Plot category performance grouped by student profile."""
        category_cols = [col for col in self.processed_df.columns if col.endswith('_WeightedScore')]
        
        plt.figure(figsize=(15, 8))
        
        for i, category in enumerate(category_cols):
            plt.subplot(2, 3, i+1)
            category_name = category.replace('_WeightedScore', '')
            
            # Group by profile and plot
            profile_data = [self.processed_df[self.processed_df['Student_Profile'] == profile][category] 
                           for profile in ['A', 'B', 'C', 'D']]
            
            plt.boxplot(profile_data, labels=['A', 'B', 'C', 'D'], patch_artist=True)
            plt.title(f'{category_name} by Profile', fontsize=12, fontweight='bold')
            plt.ylabel('Weighted Score', fontsize=10)
            plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_comprehensive_report(self) -> None:
        """Generate a comprehensive EDA report with all visualizations and statistics."""
        logger.info("Generating comprehensive EDA report...")
        
        # Basic info from parent class
        self.get_basic_info()
        
        # Student-specific analysis
        print("\n" + "="*50)
        print("STUDENT PROFILE ANALYSIS")
        print("="*50)
        print(f"Total Students: {len(self.processed_df)}")
        print(f"Profile Distribution:\n{self.get_student_profile_distribution()}")
        
        print("\n" + "="*50)
        print("CATEGORY STATISTICS")
        print("="*50)
        print(self.get_category_statistics())
        
        # Generate all plots
        self.plot_student_profile_distribution()
        self.plot_category_performance()
        self.plot_total_score_distribution()
        self.plot_category_correlation()
        self.plot_profile_by_category()
        
        logger.info("Comprehensive EDA report completed!")


def main():
    """Main function to run the EDA analysis."""
    # File paths
    raw_path = 'dataset/raw/Stundent_Response_Sheet.xlsx'
    processed_path = 'dataset/processed/weighted_scores.xlsx'
    
    try:
        # Create EDA instance
        eda = StudentResponseEDA(raw_path, processed_path)
        
        # Generate comprehensive report
        eda.generate_comprehensive_report()
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main() 