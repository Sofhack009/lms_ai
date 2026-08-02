"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
Enhanced with dynamic model versioning and saving.
"""

import os
import logging
from datetime import datetime
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from keras.optimizers import Adam, SGD, RMSprop
from glob import glob

# Configure logging for training process
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Trainer:
    def __init__(self, model, train_ds, val_ds, config, class_weights=None):
        # Store model, datasets, config, and class weights
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.config = config
        self.epochs = config.model.epochs
        self.class_weights = class_weights

        # Generate a new versioned checkpoint path for saving the model
        self.versioned_ckpt_path = self._get_versioned_checkpoint_path()

        # Initialize training callbacks (early stopping, checkpoints, tensorboard)
        self.callbacks = self._init_callbacks()

    def _get_versioned_checkpoint_path(self):
        # Determine the directory where model checkpoints will be saved
        base_dir = os.path.dirname(self.config.model.checkpoint_path)
        os.makedirs(base_dir, exist_ok=True)

        # Search for existing versioned model files (e.g., model_v1.keras, model_v2.keras)
        existing = glob(os.path.join(base_dir, "model_v*.keras"))

        # Extract existing version numbers from filenames
        versions = [int(f.split("_v")[-1].split(".")[0]) for f in existing if "_v" in f]

        # Determine the next version number
        new_version = max(versions, default=0) + 1

        # Construct full path for the new versioned model
        path = os.path.join(base_dir, f"model_v{new_version}.keras")
        logger.info(f"Determined new model version: v{new_version} -> {path}")
        return path

    def _init_callbacks(self):
        # Initialize list of training callbacks
        callbacks = []

        # Add early stopping if enabled in config
        if self.config.callbacks.use_early_stopping:
            callbacks.append(EarlyStopping(
                monitor='val_loss',          # Monitor validation loss
                patience=5,                  # Wait 5 epochs before stopping
                restore_best_weights=True,   # Restore best weights at end
                verbose=1
            ))

        # Add model checkpointing callback to save best model
        callbacks.append(ModelCheckpoint(
            filepath=self.versioned_ckpt_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ))

        # Set up TensorBoard logging directory using timestamp
        log_dir = os.path.join(
            self.config.callbacks.tensorboard_log_dir,
            getattr(self.config, "experiment_name", "default_exp"),
            datetime.now().strftime('%Y%m%d-%H%M%S')
        )
        callbacks.append(TensorBoard(log_dir=log_dir))

        return callbacks

    def train(self):
        # Choose optimizer and loss function from config
        optimizer = self._get_optimizer()
        loss_fn = self.config.model.loss

        # Compile the Keras model with optimizer, loss, and evaluation metrics
        self.model.compile(
            optimizer=optimizer,
            loss=loss_fn,
            metrics=self.config.eval.metrics
        )

        logger.info("Starting training for %d epochs...", self.epochs)

        # Train the model using training and validation datasets
        self.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=self.epochs,
            callbacks=self.callbacks,
            verbose=2,
            class_weight=self.class_weights  # Apply class weights for imbalance
        )

        logger.info("Training complete. Best model saved to: %s", self.versioned_ckpt_path)

    def _get_optimizer(self):
        # Get optimizer type and learning rate from config
        opt = self.config.model.optimizer.lower()
        lr = self.config.model.learning_rate

        # Return corresponding optimizer instance
        if opt == "adam":
            return Adam(learning_rate=lr)
        elif opt == "sgd":
            return SGD(learning_rate=lr)
        elif opt == "rmsprop":
            return RMSprop(learning_rate=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {opt}")
