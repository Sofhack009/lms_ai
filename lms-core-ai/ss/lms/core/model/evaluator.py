"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

import numpy as np
import logging
from sklearn.metrics import classification_report, accuracy_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Evaluator:
    def __init__(self, model, val_ds, label_encoder=None):
        self.model = model
        self.val_ds = val_ds
        self.label_encoder = label_encoder  # Optional, improves interpretability

    def evaluate(self):
        logger.info("Running evaluation...")

        # Predict
        y_true = []
        y_pred = []

        for X_batch, y_batch in self.val_ds:
            preds = self.model.predict(X_batch)
            y_pred.extend(np.argmax(preds, axis=1))
            y_true.extend(np.argmax(y_batch.numpy(), axis=1))

        # Accuracy
        acc = accuracy_score(y_true, y_pred)
        logger.info("Evaluation Accuracy: %.4f", acc)

        # Class name mapping
        if self.label_encoder:
            target_names = list(self.label_encoder.classes_)
        else:
            target_names = [str(i) for i in range(np.max(y_true) + 1)]

        # Classification report
        report_dict = classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )

        return {
            "accuracy": acc,
            "report": report_dict
        }
