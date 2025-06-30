"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

import os
import logging
from datetime import datetime
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from keras.optimizers import Adam, SGD, RMSprop

# Configure logging for training process
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Trainer:
    def __init__(self, model, train_ds, val_ds, config, class_weights=None):
        # Initialize with model, datasets, and config
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.config = config
        self.epochs = config.model.epochs
        self.class_weights = class_weights
        self.callbacks = self._init_callbacks()  # Set up training callbacks

    def _init_callbacks(self):
        callbacks = []

        # Add early stopping if configured
        if self.config.callbacks.use_early_stopping:
            callbacks.append(EarlyStopping(
                monitor='val_loss',          # Watch validation loss
                patience=5,                  # Stop after 5 epochs with no improvement
                restore_best_weights=True,   # Restore best weights on stop
                verbose=1
            ))

        # Prepare model checkpoint path
        ckpt_path = self.config.model.checkpoint_path
        if not ckpt_path.endswith(".keras"):
            logger.warning("Switching checkpoint format to '.keras' as recommended.")
            ckpt_path = os.path.splitext(ckpt_path)[0] + ".keras"

        # Save best model based on validation loss
        callbacks.append(ModelCheckpoint(
            filepath=ckpt_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ))

        # Construct a unique log directory using experiment name and timestamp
        log_dir = os.path.join(
            self.config.callbacks.tensorboard_log_dir,
            getattr(self.config, "experiment_name", "default_exp"),
            datetime.now().strftime('%Y%m%d-%H%M%S')
        )
        callbacks.append(TensorBoard(log_dir=log_dir))

        return callbacks

    def train(self):
        # Retrieve optimizer and loss from config
        optimizer = self._get_optimizer()
        loss_fn = self.config.model.loss

        # Compile the model with given loss, optimizer, and metrics
        self.model.compile(
            optimizer=optimizer,
            loss=loss_fn,
            metrics=self.config.eval.metrics
        )

        logger.info("Starting training for %d epochs...", self.epochs)

        # Fit the model on training data with validation and callbacks
        self.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=self.epochs,
            callbacks=self.callbacks,
            verbose=2,
            class_weight=self.class_weights
        )

        logger.info("Training complete. Best model saved to: %s", self.config.model.checkpoint_path)

    def _get_optimizer(self):
        # Select optimizer based on config setting
        opt = self.config.model.optimizer.lower()
        lr = self.config.model.learning_rate
        if opt == "adam":
            return Adam(learning_rate=lr)
        elif opt == "sgd":
            return SGD(learning_rate=lr)
        elif opt == "rmsprop":
            return RMSprop(learning_rate=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {opt}")
