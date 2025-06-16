class ModelFactory:
    def __init__(self, config):
        self.config = config

    def build_model(self):
        model_type = self.config.get("model_type", "neural_net")
        if model_type == "neural_net":
            # Replace with actual model logic
            print("Building Neural Network model")
            return "NeuralNetModel()"
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
