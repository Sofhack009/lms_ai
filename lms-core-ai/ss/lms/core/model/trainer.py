class Trainer:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config

    def train(self):
        # Training loop logic
        print("Training model with config:", self.config)
