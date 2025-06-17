from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
import os

class Trainer:
    def __init__(self, model, dataset, config):
        self.model = model
        self.dataset = dataset
        self.config = config
        self.epochs = config.get('epochs', 20)
        self.callbacks = self._init_callbacks()

    def _init_callbacks(self):
        callbacks = []
        if self.config.get('use_early_stopping', True):
            callbacks.append(EarlyStopping(monitor='loss', patience=3))
        ckpt_path = self.config.get('checkpoint_path', 'model_checkpoint.h5')
        callbacks.append(ModelCheckpoint(ckpt_path, save_best_only=True))
        log_dir = self.config.get('tensorboard_log_dir', 'logs')
        callbacks.append(TensorBoard(log_dir=log_dir))
        return callbacks

    def train(self):
        self.model.fit(self.dataset,
                       epochs=self.epochs,
                       callbacks=self.callbacks)
