"""
Main Entry Point for Quora Duplicate Question Detection Pipeline
Advanced version with CLI - Professional MLOps tool
"""
import sys
import argparse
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


def run_data_pipeline(args):
    """Run data ingestion, preprocessing, and validation"""
    logger.info("="*70)
    logger.info("RUNNING DATA PIPELINE")
    logger.info("="*70)

    from src.data_pipeline.ingest import ingest_data
    from src.data_pipeline.preprocess import preprocess_data
    from src.data_pipeline.validate import validate_data

    config = load_config(args.config)

    df = ingest_data(config)
    df = preprocess_data(df, config)
    validate_data(df, config)

    logger.info("✅ Data pipeline completed!")


def run_feature_engineering(args):
    """Run feature engineering"""
    logger.info("="*70)
    logger.info("RUNNING FEATURE ENGINEERING")
    logger.info("="*70)

    import pandas as pd
    from src.features.build_features import build_features

    config = load_config(args.config)

    # Load preprocessed data
    processed_path = config['paths']['processed_data']
    df = pd.read_csv(processed_path)

    # Build features
    df_features = build_features(df, mode='train')

    logger.info(f"✅ Feature engineering completed! Shape: {df_features.shape}")


def run_training(args):
    """Run model training"""
    logger.info("="*70)
    logger.info("RUNNING MODEL TRAINING")
    logger.info("="*70)

    from src.training.train import train_models

    trained_models = train_models(args.config)

    logger.info("\nTrained Models:")
    for model_name, info in trained_models.items():
        logger.info(f"  • {model_name}: Accuracy = {info['metrics']['accuracy']:.4f}")

    logger.info("✅ Model training completed!")


def run_tuning(args):
    """Run hyperparameter tuning"""
    logger.info("="*70)
    logger.info("RUNNING HYPERPARAMETER TUNING")
    logger.info("="*70)

    from src.training.tune import tune_models

    tuned_models = tune_models(args.config)

    if tuned_models:
        logger.info("\nTuned Models:")
        for model_name, info in tuned_models.items():
            logger.info(f"  • {model_name}: Accuracy = {info['metrics']['accuracy']:.4f}")
            logger.info(f"    Best params: {info['params']}")

    logger.info("✅ Hyperparameter tuning completed!")


def run_evaluation(args):
    """Run model evaluation"""
    logger.info("="*70)
    logger.info("RUNNING MODEL EVALUATION")
    logger.info("="*70)

    from src.training.evaluate import main as evaluate_main

    evaluate_main()

    logger.info("✅ Model evaluation completed!")


def run_serve(args):
    """Start API server"""
    logger.info("="*70)
    logger.info("STARTING API SERVER")
    logger.info("="*70)

    import uvicorn

    logger.info(f"Starting server on {args.host}:{args.port}")
    logger.info(f"API docs: http://{args.host}:{args.port}/docs")

    uvicorn.run(
        "src.serving.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


def run_all(args):
    """Run complete pipeline"""
    logger.info("="*70)
    logger.info("RUNNING COMPLETE ML PIPELINE")
    logger.info("="*70)

    # Run all steps
    run_data_pipeline(args)
    run_feature_engineering(args)
    run_training(args)

    logger.info("\n" + "="*70)
    logger.info("COMPLETE PIPELINE FINISHED! 🎉")
    logger.info("="*70)
    logger.info("\nTo start API server, run:")
    logger.info(f"  python {sys.argv[0]} serve")


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Quora Duplicate Question Detection - MLOps Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python main.py all

  # Run individual steps
  python main.py data          # Data pipeline only
  python main.py features      # Feature engineering only
  python main.py train         # Training only
  python main.py tune          # Hyperparameter tuning
  python main.py evaluate      # Model evaluation

  # Start API server
  python main.py serve
  python main.py serve --port 8001 --reload

  # With custom config
  python main.py train --config custom_config.yaml
        """
    )

    parser.add_argument(
        '--config',
        type=str,
        default='src/config/config.yaml',
        help='Path to configuration file (default: src/config/config.yaml)'
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Subcommands
    subparsers.add_parser('all', help='Run complete pipeline (data + features + training)')
    subparsers.add_parser('data', help='Run data pipeline (ingest + preprocess + validate)')
    subparsers.add_parser('features', help='Run feature engineering')
    subparsers.add_parser('train', help='Run model training')
    subparsers.add_parser('tune', help='Run hyperparameter tuning')
    subparsers.add_parser('evaluate', help='Run model evaluation')

    # Serve command with options
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', default='0.0.0.0', help='Host address')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port number')
    serve_parser.add_argument('--reload', action='store_true', help='Enable auto-reload')

    args = parser.parse_args()

    # Show help if no command provided
    if not args.command:
        parser.print_help()
        sys.exit(0)

    # Route to appropriate function
    try:
        commands = {
            'all': run_all,
            'data': run_data_pipeline,
            'features': run_feature_engineering,
            'train': run_training,
            'tune': run_tuning,
            'evaluate': run_evaluation,
            'serve': run_serve
        }

        commands[args.command](args)

    except KeyboardInterrupt:
        logger.info("\n\nOperation interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
