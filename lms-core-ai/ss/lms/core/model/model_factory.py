"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Dropout, LayerNormalization
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from typing import List
from ss.lms.core.model.config_loader import ModelConfig

class ModelFactory:
    def __init__(self, config: ModelConfig, input_dim: int, num_classes: int):
        # Store validated model configuration, input feature size, and number of output classes
        self.config = config
        self.input_dim = input_dim
        self.num_classes = num_classes

    def build_model(self):
        # Extract model hyperparameters directly from the config
        hidden_units: List[int] = self.config.hidden_units
        dropout_rate: float = self.config.dropout
        learning_rate: float = self.config.learning_rate
        loss_function: str = self.config.loss
        optimizer_name: str = self.config.optimizer.lower()

        # Optional fields provided via dict fallback
        activation_fn: str = self.config.dict().get('activation', 'relu')  # Default to 'relu'
        use_layer_norm: bool = self.config.dict().get('use_layer_norm', False)  # Default to False

        # Initialize sequential model
        model = Sequential()

        # Input layer (explicitly defined for clarity)
        model.add(Input(shape=(self.input_dim,)))

        # First hidden layer
        model.add(Dense(hidden_units[0], activation=activation_fn))
        if use_layer_norm:
            model.add(LayerNormalization())  # Apply layer normalization if enabled

        # Add additional hidden layers
        for units in hidden_units[1:]:
            model.add(Dense(units, activation=activation_fn))
            if use_layer_norm:
                model.add(LayerNormalization())
            if dropout_rate > 0:
                model.add(Dropout(dropout_rate))  # Apply dropout if specified

        # Output layer with softmax for multi-class classification
        model.add(Dense(self.num_classes, activation='softmax'))

        # Select optimizer based on configuration
        optimizer = self._get_optimizer(optimizer_name, learning_rate)

        # Compile the model with optimizer, loss function, and accuracy metric
        model.compile(
            optimizer=optimizer,
            loss=loss_function,
            metrics=['accuracy']
        )

        # Print model architecture summary
        model.summary()

        return model

    def _get_optimizer(self, name: str, lr: float):
        # Return the appropriate optimizer instance
        if name == 'adam':
            return Adam(learning_rate=lr)
        elif name == 'sgd':
            return SGD(learning_rate=lr)
        elif name == 'rmsprop':
            return RMSprop(learning_rate=lr)
        else:
            # Raise error if optimizer not supported
            raise ValueError(f"Unsupported optimizer: {name}")
# End of file
# This module provides a factory for creating Keras models based on a configuration schema.