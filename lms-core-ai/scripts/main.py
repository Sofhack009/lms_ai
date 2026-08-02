import argparse
import sys
from ss.lms.core.utils.logger import get_logger
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer
from ss.lms.core.model.evaluator import Evaluator
from tensorflow.keras.models import load_model

def train(args):
    logger = get_logger("train")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    logger.info("Loading data...")
    dataloader = DataLoader(config)
    data_bundle = dataloader.load_data()
    train_ds = data_bundle.train_ds
    val_ds = data_bundle.val_ds
    num_classes = data_bundle.num_classes

    # Infer input dimension from training data
    for X_batch, _ in train_ds.take(1):
        input_dim = X_batch.shape[1]

    logger.info("Building model...")
    model = ModelFactory(config, input_dim, num_classes).build_model()

    logger.info("Starting training for %d epochs...", config.get("epochs"))
    Trainer(model, train_ds, val_ds, config).train()
    logger.info("Training complete. Model saved to %s", config.get("checkpoint_path"))


def evaluate(args):
    logger = get_logger("evaluate")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    logger.info("Loading model...")
    model = load_model(config.get("checkpoint_path"))

    logger.info("Loading evaluation data...")
    dataloader = DataLoader(config)
    _, val_ds, _ = dataloader.load_data()

    logger.info("Evaluating model...")
    evaluator = Evaluator(model, val_ds, dataloader.get_label_encoder())
    results = evaluator.evaluate()

    # Extract accuracy
    accuracy = results.get("accuracy")
    if accuracy is not None:
        logger.info("Accuracy: %.4f", accuracy)
    else:
        logger.warning("No accuracy value returned.")

    # Log detailed classification report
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
    parser = argparse.ArgumentParser(
        description="ss-lms-core AI: train and evaluate your model"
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
