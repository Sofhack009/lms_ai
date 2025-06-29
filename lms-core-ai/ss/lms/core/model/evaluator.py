"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

import numpy as np
import logging
from sklearn.metrics import classification_report, accuracy_score
from ss.lms.core.model.config_loader import FullConfig

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Evaluator:
    def __init__(self, model, val_ds, config: FullConfig, label_encoder=None):
        self.model = model
        self.val_ds = val_ds
        self.config = config
        self.label_encoder = label_encoder

    def evaluate(self):
        logger.info("Running evaluation...")

        y_true = []
        y_pred = []

        # Run inference and collect predictions vs true labels
        for X_batch, y_batch in self.val_ds:
            preds = self.model.predict(X_batch)
            y_pred.extend(np.argmax(preds, axis=1))
            y_true.extend(np.argmax(y_batch.numpy(), axis=1))

        acc = accuracy_score(y_true, y_pred)
        logger.info("Evaluation Accuracy: %.4f", acc)

        # Determine available class indices from the validation labels
        present_classes = sorted(set(y_true))

        # Try to retrieve class names safely
        if self.label_encoder:
            all_class_names = list(self.label_encoder.classes_)
        elif self.config.data.labels:
            all_class_names = self.config.data.labels
        else:
            all_class_names = [str(i) for i in range(max(present_classes) + 1)]

        # Filter class names based on present classes
        try:
            target_names = [all_class_names[i] for i in present_classes]
        except IndexError:
            logger.warning("Mismatch in label indices and class names; falling back to default names")
            target_names = [str(i) for i in present_classes]

        report_dict = classification_report(
            y_true,
            y_pred,
            labels=present_classes,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )

        return {
            "accuracy": acc,
            "report": report_dict
        }
