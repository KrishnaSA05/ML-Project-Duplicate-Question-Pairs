"""
Main Entry Point for Quora Duplicate Question Detection Pipeline
Simple version - Runs complete pipeline sequentially
"""
import sys
import yaml
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_complete_pipeline():
    """
    Run the complete ML pipeline from start to finish

    Steps:
    1. Data ingestion & preprocessing
    2. Feature engineering
    3. Model training
    4. Model evaluation

    To serve API afterwards, run:
        uvicorn src.serving.app:app --reload
    """
    try:
        logger.info("="*70)
        logger.info("STARTING COMPLETE ML PIPELINE")
        logger.info("="*70)

        # Step 1: Data Pipeline
        logger.info("\n" + "="*70)
        logger.info("STEP 1/3: DATA PIPELINE")
        logger.info("="*70)

        from src.data_pipeline.ingest import ingest_data
        from src.data_pipeline.preprocess import preprocess_data
        from src.data_pipeline.validate import validate_data

        config = load_config()

        logger.info("Running data ingestion...")
        df = ingest_data(config)

        logger.info("Running data preprocessing...")
        df = preprocess_data(df, config)

        logger.info("Running data validation...")
        validate_data(df, config)

        logger.info("✅ Data pipeline completed successfully!")

        # Step 2: Feature Engineering
        logger.info("\n" + "="*70)
        logger.info("STEP 2/3: FEATURE ENGINEERING")
        logger.info("="*70)

        from src.features.build_features import build_features

        logger.info("Building features...")
        df_features = build_features(df, mode='train')

        logger.info(f"✅ Feature engineering completed! Shape: {df_features.shape}")

        # Step 3: Model Training
        logger.info("\n" + "="*70)
        logger.info("STEP 3/3: MODEL TRAINING")
        logger.info("="*70)

        from src.training.train import train_models

        logger.info("Training models...")
        trained_models = train_models()

        logger.info("✅ Model training completed successfully!")

        # Summary
        logger.info("\n" + "="*70)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY! 🎉")
        logger.info("="*70)

        logger.info("\nTrained Models:")
        for model_name, info in trained_models.items():
            logger.info(f"  • {model_name.upper()}")
            logger.info(f"    - Accuracy: {info['metrics']['accuracy']:.4f}")
            logger.info(f"    - Path: {info['path']}")

        logger.info("\n" + "="*70)
        logger.info("NEXT STEPS:")
        logger.info("="*70)
        logger.info("\n1. Start the API server:")
        logger.info("   uvicorn src.serving.app:app --reload")
        logger.info("\n2. Access API documentation:")
        logger.info("   http://localhost:8000/docs")
        logger.info("\n3. View MLflow experiments:")
        logger.info("   mlflow ui")
        logger.info("   http://localhost:5000")
        logger.info("\n4. Test API:")
        logger.info("   python test_api.py")
        logger.info("="*70)

        return trained_models

    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        raise


def main():
    """Main function"""
    try:
        run_complete_pipeline()
    except KeyboardInterrupt:
        logger.info("\n\nPipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
