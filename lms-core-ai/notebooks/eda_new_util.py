import pandas as pd
import os

# Path setup
RAW_PATH = 'dataset/raw/Stundent_Response_Sheet.xlsx'
PROCESSED_PATH = 'dataset/processed/weighted_scores.xlsx'

# Read Excel file (try multi-level header, fallback to single)
try:
    df = pd.read_excel(RAW_PATH, header=[0, 1])
except ValueError:
    df = pd.read_excel(RAW_PATH)

# Remove columns with 'Unnamed' in top-level header if multi-index
if isinstance(df.columns, pd.MultiIndex):
    good_cols = ~df.columns.get_level_values(0).str.contains('^Unnamed', na=False)
    df = df.loc[:, good_cols]

# Prepare result storage - one row per student
result_data = []

# If multi-index columns, group by top-level (main category)
if isinstance(df.columns, pd.MultiIndex):
    main_categories = df.columns.get_level_values(0).unique()
    
    # Process each student (row)
    for idx, student_row in df.iterrows():
        student_result = {'Student_ID': idx}  # or use actual student ID if available
        
        for cat in main_categories:
            sub_cols = [col for col in df.columns if col[0] == cat]
            if not sub_cols:
                student_result[f'{cat}_WeightedScore'] = 0
                continue
            
            # Get values for this student's subcategories in this category
            sub_values = student_row[sub_cols]
            sub_sum = sub_values.sum()
            n_sub = len(sub_cols)
            # Calculate percentage: (sum/total_possible) * 100, then convert to 1-10 scale
            # Assuming each subcategory has a max score of 4, total_possible = n_sub * 4
            total_possible = n_sub * 4
            percentage = (sub_sum / total_possible) * 100 if total_possible > 0 else 0
            weighted = min(round(percentage / 10), 10)  # Convert to 1-10 scale, max 10
            student_result[f'{cat}_WeightedScore'] = weighted
        
        # Calculate total weighted score and assign profile
        total_score = sum([student_result[f'{cat}_WeightedScore'] for cat in main_categories])
        if total_score > 35:
            student_result['Student_Profile'] = 'A'
        elif total_score >= 25:
            student_result['Student_Profile'] = 'B'
        elif total_score >= 15:
            student_result['Student_Profile'] = 'C'
        else:
            student_result['Student_Profile'] = 'D'
        
        result_data.append(student_result)
else:
    # Single-level columns: treat each column as a category
    for idx, student_row in df.iterrows():
        student_result = {'Student_ID': idx}
        
        for col in df.columns:
            sub_sum = student_row[col]
            # Use same logic: (sum/total_possible) * 100, where total_possible = 4
            percentage = (sub_sum / 4) * 100  # since max score per category is 4
            weighted = min(round(percentage / 10), 10)  # Convert to 1-10 scale, max 10
            student_result[f'{col}_WeightedScore'] = weighted
        
        # Calculate total weighted score and assign profile
        total_score = sum([student_result[f'{col}_WeightedScore'] for col in df.columns])
        if total_score > 35:
            student_result['Student_Profile'] = 'A'
        elif total_score >= 25:
            student_result['Student_Profile'] = 'B'
        elif total_score >= 15:
            student_result['Student_Profile'] = 'C'
        else:
            student_result['Student_Profile'] = 'D'
        
        result_data.append(student_result)

# Save to Excel
result_df = pd.DataFrame(result_data)
os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
result_df.to_excel(PROCESSED_PATH, index=False)
print(f"Weighted scores for {len(result_df)} students saved to {PROCESSED_PATH}")
print(f"Columns: {result_df.columns.tolist()}") 