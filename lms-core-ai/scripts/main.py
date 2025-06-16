from ss.lms.core.utils.logger import get_logger
from ss.lms.core.model.config_loader import ConfigLoader
from ss.lms.core.model.dataloader import DataLoader
from ss.lms.core.model.model_factory import ModelFactory
from ss.lms.core.model.trainer import Trainer

def main():
    logger = get_logger()
    logger.info("Loading configuration...")
    config = ConfigLoader.load_config("config/config.yaml")

    logger.info("Initializing DataLoader...")
    loader = DataLoader(config)
    X, y = loader.load_data()

    logger.info("Building model...")
    model = ModelFactory(config).build_model()

    logger.info("Starting training...")
    trainer = Trainer(model, (X, y), config)
    trainer.train()

if __name__ == "__main__":
    main()
