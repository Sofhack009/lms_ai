import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.student.trainer import Trainer
from backend.services.student.evaluator import Evaluator
from backend.app.services.student.predictor import Predictor


DATA_PATH = "dataset/processed/train_dataset.xlsx"

if __name__ == "__main__":
    # Train the model
    print("🔧 Training the model...")
    trainer = Trainer()
    trainer.train(DATA_PATH)

    # Evaluate the model

    print("\n📊 Evaluating the model...")
    evaluator = Evaluator()
    report = evaluator.evaluate(DATA_PATH)
    for metric, scores in report.items():
        print(f"{metric}: {scores}")

    # Predict a sample

    print("\n🔮 Making a prediction...")
    predictor = Predictor()
    sample_input = [12.4, 3.2, 1.1, 2.3]  # Make sure this matches your actual feature count
    prediction = predictor.predict(sample_input)
    print("Prediction Output:")
    print(f"  Predicted Class: {prediction['predicted_class']}")
    print(f"  Confidence Score: {prediction['confidence']}")
