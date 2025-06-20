from ss.lms.core.utils.logger import get_logger
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer
from ss.lms.core.model.evaluator import Evaluator

def main():
    logger = get_logger()
    logger.info("Loading configuration...")
    config = ConfigLoader.load_config("config/config.yaml")

    logger.info("Loading data...")
    dataset, num_classes = DataLoader(config).load_data()

    # infer input_dim from dataset element spec
    for X_batch, _ in dataset.take(1):  # type: ignore
        input_dim = X_batch.shape[1]

    logger.info("Building model...")
    model = ModelFactory(config, input_dim, num_classes).build_model()

    logger.info("Starting training...")
    Trainer(model, dataset, config).train()

    logger.info("Evaluating model...")
    eval_results = Evaluator(model, dataset).evaluate()
    logger.info(f"\n\nEvaluation Accuracy: {eval_results['accuracy']}")

if __name__ == "__main__":
    main()
