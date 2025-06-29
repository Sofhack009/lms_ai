# lms-core-ai/scripts/main.py
# -----------------------------------
# Author: Lokesh / LMS-AI Team
# Description: CLI interface to train or evaluate the structured neural network model using a YAML config.
# Usage:
#   python main.py -c config/config.yaml train 
#   python main.py -c config/config.yaml evaluate 
# -----------------------------------

import argparse
import sys
from ss.lms.core.utils.logger import get_logger
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer
from ss.lms.core.model.evaluator import Evaluator
from ss.lms.core.model.model_loader import ModelLoader

def train(args):
    """Train the model using provided configuration."""
    logger = get_logger("train")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    logger.info("Loading data...")
    dataloader = DataLoader(config)

    data_bundle = dataloader.load_data()
    train_ds = data_bundle.train_ds
    val_ds = data_bundle.val_ds
    num_classes = data_bundle.num_classes
    class_weights = data_bundle.class_weights

    # Infer model input dimension from first training batch
    input_dim = None
    for X_batch, _ in train_ds.take(1):  # type: ignore
        if X_batch is None:
            raise ValueError("Training dataset is empty")
        input_dim = X_batch.shape[1]

    if input_dim is None:
        raise ValueError("Unable to infer input dimension from training data")


    logger.info("Building model...")
    model = ModelFactory(config, input_dim, num_classes).build_model() 

    logger.info("Starting training for %d epochs...", config.get("epochs"))
    Trainer(model, train_ds, val_ds, config, class_weights).train()
    logger.info("Training complete. Model saved to %s", config.get("checkpoint_path"))


def evaluate(args):
    
    """Evaluate the trained model using validation set and print classification report."""

    logger = get_logger("evaluate")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    logger.info("Loading model from checkpoint...")
    checkpoint_path = ConfigLoader.get_checkpoint_path(config)
    model = ModelLoader.load(checkpoint_path)

    logger.info("Loading evaluation data...")
    dataloader = DataLoader(config)
    _, val_ds, _ = dataloader.load_data()

    logger.info("Evaluating model...")
    evaluator = Evaluator(model, val_ds, dataloader.get_label_encoder())
    results = evaluator.evaluate()

    # Accuracy
    accuracy = results.get("accuracy")
    if accuracy is not None:
        logger.info("Accuracy: %.4f", accuracy)
    else:
        logger.warning("No accuracy value returned.")

    # Classification report
    report = results.get("report", {})
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            logger.info(
                "%s -> precision: %.4f, recall: %.4f, f1-score: %.4f",
                label,
                metrics.get("precision", 0.0),
                metrics.get("recall", 0.0),
                metrics.get("f1-score", 0.0)
            )


def main():
    """Entry point for command-line interface (CLI)."""
    parser = argparse.ArgumentParser(
        description="ss-lms-core AI: Train or evaluate a student modeling network"
    )
    parser.add_argument(
        "-c", "--config", default="config/config.yaml",
        help="Path to YAML configuration file"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("train", help="Train the model")
    subparsers.add_parser("evaluate", help="Evaluate the trained model")

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
