"""
# lms-core-ai/ss/lms/core/metrics/report_generator.py
# This module generates evaluation reports for model predictions.
# It computes core metrics like accuracy, precision, recall, F1-score,
# and confusion matrix, and saves them in both JSON and CSV formats.

run : python -m ss.lms.core.metrics.report_generator
"""

import os
import json
import csv
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class ReportGenerator:
    def __init__(self, output_dir: str):
        # Ensure the output directory exists to store reports
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate(self, y_true, y_pred, model_version: str):
        # Compute core evaluation metrics using sklearn
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
            "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average='weighted', zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()  # Convert to list for JSON serialization
        }

        # Save metrics in JSON format for structured analysis or API usage
        report_path = os.path.join(self.output_dir, f"{model_version}_report.json")
        with open(report_path, "w") as f:
            json.dump(metrics, f, indent=4)

        # Save metrics in CSV format for readability and spreadsheet tools
        csv_path = os.path.join(self.output_dir, f"{model_version}_report.csv")
        with open(csv_path, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Metric", "Value"])
            for k, v in metrics.items():
                # If metric is a list (e.g. confusion matrix), convert to string
                writer.writerow([k, v if not isinstance(v, list) else str(v)])

        # Return the dictionary of metrics for further use
        return metrics
