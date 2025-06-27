"""
Author: LMS-AI Team
Description: This module is part of the ss.lms.core package for structured student modeling and prediction.
"""

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

class ModelFactory:
    def __init__(self, config, input_dim, num_classes):
        self.config = config
        self.input_dim = input_dim
        self.num_classes = num_classes

    def build_model(self):
        hidden_units = self.config.get('hidden_units', [])
        dropout_rate = self.config.get('dropout', 0.0)
        learning_rate = self.config.get('learning_rate', 0.001)

        model = Sequential()
        # model.add(Dense(hidden_units[0], activation='relu', input_shape=(self.input_dim,)))
        model.add(Input(shape=(self.input_dim,)))
        model.add(Dense(hidden_units[0], activation='relu'))


        for units in hidden_units[1:]:
            model.add(Dense(units, activation='relu'))
            if dropout_rate > 0:
                model.add(Dropout(dropout_rate))
        model.add(Dense(self.num_classes, activation='softmax'))

        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer,
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        return model
