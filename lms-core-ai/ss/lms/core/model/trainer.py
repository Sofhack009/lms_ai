from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
import tensorflow as tf
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class Trainer:
    def __init__(self, model, train_ds, val_ds, config):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.config = config
        self.epochs = config.get('epochs', 20)
        self.callbacks = self._init_callbacks()

    def _init_callbacks(self):
        callbacks = []

        # Early Stopping
        if self.config.get('use_early_stopping', True):
            callbacks.append(EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ))

        # Checkpoint
        ckpt_path = self.config.get('checkpoint_path', 'model_checkpoint.h5')
        callbacks.append(ModelCheckpoint(
            ckpt_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ))

        # TensorBoard
        log_dir = os.path.join(
            self.config.get('tensorboard_log_dir', 'logs'),
            datetime.now().strftime('%Y%m%d-%H%M%S')
        )
        callbacks.append(TensorBoard(log_dir=log_dir))

        return callbacks

    def train(self):
        # Compile model with dynamic optimizer and loss
        optimizer = self._get_optimizer()
        loss_fn = self.config.get('loss', 'categorical_crossentropy')

        self.model.compile(
            optimizer=optimizer,
            loss=loss_fn,
            metrics=['accuracy']
        )

        logger.info("Starting training for %d epochs...", self.epochs)

        self.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=self.epochs,
            callbacks=self.callbacks,
            verbose=2
        )

        logger.info("Training complete. Best model saved to: %s", self.config.get("checkpoint_path"))

    def _get_optimizer(self):
        opt = self.config.get("optimizer", "adam").lower()
        lr = self.config.get("learning_rate", 0.001)
        if opt == "adam":
            return tf.keras.optimizers.Adam(learning_rate=lr)
        elif opt == "sgd":
            return tf.keras.optimizers.SGD(learning_rate=lr)
        elif opt == "rmsprop":
            return tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            raise ValueError(f"Unsupported optimizer: {opt}")
