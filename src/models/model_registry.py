"""
Model Registry Module
Handles saving, loading, and versioning of trained models
"""
import joblib
import json
from pathlib import Path
from datetime import datetime
import yaml
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_model(model, model_name: str, metrics: dict = None, config_path: str = "src/config/config.yaml"):
    """
    Save model with timestamp and metadata

    Args:
        model: Trained model object
        model_name: Name of the model (e.g., 'random_forest', 'xgboost')
        metrics: Dictionary of performance metrics
        config_path: Path to configuration file

    Returns:
        Path to saved model
    """
    try:
        config = load_config(config_path)
        models_dir = Path(config['paths']['models_dir'])
        models_dir.mkdir(parents=True, exist_ok=True)

        # Create timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"{model_name}_{timestamp}.pkl"
        model_path = models_dir / model_filename

        # Save model
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")

        # Save metadata
        metadata = {
            'model_name': model_name,
            'timestamp': timestamp,
            'model_path': str(model_path),
            'metrics': metrics or {}
        }

        metadata_path = models_dir / f"{model_name}_{timestamp}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)

        logger.info(f"Metadata saved to {metadata_path}")

        return model_path

    except Exception as e:
        logger.error(f"Error saving model: {e}")
        raise


def load_model(model_path: str):
    """
    Load model from file

    Args:
        model_path: Path to model file

    Returns:
        Loaded model object
    """
    try:
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def get_best_model(model_name: str = None, metric: str = 'accuracy', config_path: str = "src/config/config.yaml"):
    """
    Get the best model based on a specific metric

    Args:
        model_name: Filter by model name (optional)
        metric: Metric to use for comparison (default: accuracy)
        config_path: Path to configuration file

    Returns:
        Path to best model, best model object
    """
    try:
        config = load_config(config_path)
        models_dir = Path(config['paths']['models_dir'])

        if not models_dir.exists():
            logger.error(f"Models directory {models_dir} does not exist")
            return None, None

        # Find all metadata files
        metadata_files = list(models_dir.glob("*_metadata.json"))

        if not metadata_files:
            logger.warning("No model metadata found")
            return None, None

        best_score = -1
        best_model_path = None

        for metadata_file in metadata_files:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)

            # Filter by model name if specified
            if model_name and metadata['model_name'] != model_name:
                continue

            # Check if metric exists
            if metric in metadata.get('metrics', {}):
                score = metadata['metrics'][metric]
                if score > best_score:
                    best_score = score
                    best_model_path = metadata['model_path']

        if best_model_path:
            logger.info(f"Best model: {best_model_path} with {metric}={best_score:.4f}")
            best_model = load_model(best_model_path)
            return best_model_path, best_model
        else:
            logger.warning(f"No model found with metric '{metric}'")
            return None, None

    except Exception as e:
        logger.error(f"Error getting best model: {e}")
        raise


def save_best_model_as_default(model_path: str, config_path: str = "src/config/config.yaml"):
    """
    Copy best model to default location for API serving

    Args:
        model_path: Path to best model
        config_path: Path to configuration file
    """
    try:
        config = load_config(config_path)
        default_model_path = Path(config['api']['model_path'])
        default_model_path.parent.mkdir(parents=True, exist_ok=True)

        # Copy model
        model = load_model(model_path)
        joblib.dump(model, default_model_path)

        logger.info(f"Best model copied to {default_model_path} for API serving")

    except Exception as e:
        logger.error(f"Error saving default model: {e}")
        raise


def list_models(config_path: str = "src/config/config.yaml"):
    """
    List all saved models with their metrics

    Args:
        config_path: Path to configuration file

    Returns:
        List of model metadata dictionaries
    """
    try:
        config = load_config(config_path)
        models_dir = Path(config['paths']['models_dir'])

        if not models_dir.exists():
            logger.warning(f"Models directory {models_dir} does not exist")
            return []

        metadata_files = list(models_dir.glob("*_metadata.json"))

        models_list = []
        for metadata_file in metadata_files:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            models_list.append(metadata)

        # Sort by timestamp (newest first)
        models_list.sort(key=lambda x: x['timestamp'], reverse=True)

        logger.info(f"Found {len(models_list)} saved models")
        return models_list

    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise


if __name__ == "__main__":
    # Demo usage
    logger.info("Model Registry Demo")

    # List all models
    models = list_models()

    if models:
        logger.info(f"\nFound {len(models)} models:")
        for model_meta in models[:5]:  # Show first 5
            logger.info(f"  - {model_meta['model_name']} ({model_meta['timestamp']})")
            if model_meta.get('metrics'):
                logger.info(f"    Metrics: {model_meta['metrics']}")
    else:
        logger.info("No models found yet. Train models first!")
