import argparse
import sys
from ss.lms.core.utils.logger import get_logger
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer
from ss.lms.core.model.evaluator import Evaluator

def train(args):
    logger = get_logger("train")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    logger.info("Loading data...")
    dataset, num_classes = DataLoader(config).load_data()

    # infer input_dim from dataset element spec
    for X_batch, _ in dataset.take(1):  # type: ignore
        input_dim = X_batch.shape[1]

    logger.info("Building model...")
    model = ModelFactory(config, input_dim, num_classes).build_model()

    logger.info("Starting training for %d epochs...", config.get("epochs"))
    Trainer(model, dataset, config).train()
    logger.info("Training complete. Model saved to %s", config.get("checkpoint_path"))


def evaluate(args):
    logger = get_logger("evaluate")
    logger.info("Loading configuration from %s", args.config)
    config = ConfigLoader.load_config(args.config)

    # Load model
    from tensorflow.keras.models import load_model
    model = load_model(config.get("checkpoint_path"))

    logger.info("Loading data for evaluation...")
    dataset, num_classes = DataLoader(config).load_data()

    logger.info("Evaluating model...")
    results = Evaluator(model, dataset).evaluate()

    # Extract accuracy
    if isinstance(results, dict) and "accuracy" in results:
        accuracy = results["accuracy"]
    else:
        accuracy = results if isinstance(results, (float, int)) else None

    if accuracy is not None:
        logger.info("Accuracy: %.4f", accuracy)
    else:
        logger.warning("No accuracy value returned from Evaluator")

    # If there's a detailed report, log it
    report = results.get("report") if isinstance(results, dict) else None
    if isinstance(report, dict):
        for label, metrics in report.items():
            if isinstance(metrics, dict):  # Avoid 'accuracy' float entry
                logger.info(
                    "%s -> precision: %.4f, recall: %.4f, f1-score: %.4f",
                    label,
                    metrics.get("precision", 0.0),
                    metrics.get("recall", 0.0),
                    metrics.get("f1-score", 0.0),
                )
            else:
                logger.debug(f"Skipping non-dict entry: {label} = {metrics}")

    else:
        logger.debug("No detailed classification report available.")


def main():
    parser = argparse.ArgumentParser(
        description="ss-lms-core AI: train and evaluate your model"
    )
    parser.add_argument(
        "-c", "--config", default="config/config.yaml",
        help="Path to YAML configuration file"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="Train the model")
    sub.add_parser("evaluate", help="Evaluate the trained model")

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
