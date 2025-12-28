"""
Logging utility for the MLOps project
Provides centralized logging configuration
"""
import logging
import sys
from pathlib import Path
import yaml


def setup_logger(name: str, config_path: str = "src/config/config.yaml") -> logging.Logger:
    """
    Set up logger with configuration from config.yaml

    Args:
        name: Logger name (usually __name__)
        config_path: Path to config.yaml

    Returns:
        Configured logger instance
    """
    # Load config
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        log_level = config['logging']['level']
        log_format = config['logging']['format']
        log_file = config['logging']['file']
    except Exception as e:
        # Fallback to defaults if config not available
        log_level = "INFO"
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        log_file = "logs/app.log"

    # Create logs directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level))

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level))
    console_formatter = logging.Formatter(log_format)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, log_level))
    file_formatter = logging.Formatter(log_format)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get or create a logger instance

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    return setup_logger(name)
