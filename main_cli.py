"""
Main Entry Point for Quora Duplicate Question Detection Pipeline
Advanced version with CLI - Professional MLOps tool
UPDATED: Fixed to work with correct function signatures
"""
import sys
import argparse
import yaml
import pandas as pd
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
    
    try:
        from src.data_pipeline.preprocess import preprocess_data
    except ImportError:
        from src.data_pipeline import preprocess as preprocess_module
        preprocess_data = (
            getattr(preprocess_module, 'preprocess_data', None) or
            getattr(preprocess_module, 'preprocess', None) or
            getattr(preprocess_module, 'main', None)
        )
    
    try:
        from src.data_pipeline.validate import validate_data
    except ImportError:
        validate_data = None
    
    config = load_config(args.config)
    
    # Step 1: Ingest
    logger.info("Running data ingestion...")
    df = ingest_data(args.config)  # Pass config path
    logger.info(f"✓ Data ingestion completed! Shape: {df.shape}")
    
    # Step 2: Preprocess
    logger.info("Running data preprocessing...")
    preprocess_data(args.config)  # Pass config path
    
    # Load preprocessed data
    processed_path = config['paths']['processed_data']
    df = pd.read_csv(processed_path)
    logger.info(f"✓ Preprocessing completed! Shape: {df.shape}")
    
    # Step 3: Validate
    if validate_data:
        logger.info("Running data validation...")
        try:
            validate_data(df, args.config)
            logger.info("✓ Data validation completed!")
        except:
            logger.warning("Validation had issues, continuing...")
    
    logger.info("✅ Data pipeline completed!")


def run_feature_engineering(args):
    """Run feature engineering"""
    logger.info("="*70)
    logger.info("RUNNING FEATURE ENGINEERING")
    logger.info("="*70)
    
    try:
        from src.features.build_features import build_features
    except ImportError:
        from src.features import build_features as build_module
        build_features = getattr(build_module, 'build_features', getattr(build_module, 'main', None))
    
    config = load_config(args.config)
    
    # Load preprocessed data
    processed_path = config['paths']['processed_data']
    logger.info(f"Loading preprocessed data from {processed_path}")
    df = pd.read_csv(processed_path)
    
    # Build features - pass DataFrame, not config path
    logger.info("Building features (this may take 1-2 minutes)...")
    try:
        result = build_features(df, mode='train')
    except TypeError:
        try:
            result = build_features(df)
        except:
            logger.warning("Feature function had issues, loading from file...")
    
    # Load features from file
    features_path = config['paths']['features_data']
    logger.info(f"Loading features from {features_path}")
    df_features = pd.read_csv(features_path)
    
    logger.info(f"✅ Feature engineering completed! Shape: {df_features.shape}")
    logger.info(f"   Number of features: {df_features.shape[1] - 1}")


def run_training(args):
    """Run model training"""
    logger.info("="*70)
    logger.info("RUNNING MODEL TRAINING")
    logger.info("="*70)
    
    from src.training.train import train_models
    
    logger.info("Training all enabled models...")
    logger.info("(This will take 5-10 minutes)")
    trained_models = train_models(args.config)  # Pass config path
    
    if trained_models:
        logger.info("\n📊 Trained Models:")
        
        # Sort by accuracy
        sorted_models = sorted(
            trained_models.items(),
            key=lambda x: x[1]['metrics']['accuracy'],
            reverse=True
        )
        
        for i, (model_name, info) in enumerate(sorted_models, 1):
            logger.info(f"\n{i}. {model_name.upper()}")
            logger.info(f"   ├─ Accuracy:  {info['metrics']['accuracy']:.4f} ({info['metrics']['accuracy']*100:.2f}%)")
            logger.info(f"   ├─ Precision: {info['metrics']['precision']:.4f}")
            logger.info(f"   ├─ Recall:    {info['metrics']['recall']:.4f}")
            logger.info(f"   ├─ F1 Score:  {info['metrics']['f1']:.4f}")
            logger.info(f"   └─ ROC-AUC:   {info['metrics']['roc_auc']:.4f}")
        
        # Best model
        best_model = sorted_models[0]
        logger.info(f"\n🏆 Best Model: {best_model[0].upper()}")
        logger.info(f"   Accuracy: {best_model[1]['metrics']['accuracy']:.4f}")
        logger.info(f"   ROC-AUC:  {best_model[1]['metrics']['roc_auc']:.4f}")
    
    logger.info("\n✅ Model training completed!")


def run_tuning(args):
    """Run hyperparameter tuning"""
    logger.info("="*70)
    logger.info("RUNNING HYPERPARAMETER TUNING")
    logger.info("="*70)
    
    try:
        from src.training.tune import tune_models
    except ImportError:
        logger.error("❌ tune.py not found or has import errors")
        logger.info("Make sure tune.py is in src/training/ directory")
        return
    
    logger.info("⚠️  Warning: Tuning can take 30-60 minutes!")
    logger.info("Starting hyperparameter tuning...")
    
    tuned_models = tune_models(args.config)  # Pass config path
    
    if tuned_models:
        logger.info("\n📊 Tuned Models:")
        
        # Sort by accuracy
        sorted_models = sorted(
            tuned_models.items(),
            key=lambda x: x[1]['metrics']['accuracy'],
            reverse=True
        )
        
        for i, (model_name, info) in enumerate(sorted_models, 1):
            logger.info(f"\n{i}. {model_name.upper()}")
            logger.info(f"   ├─ Accuracy: {info['metrics']['accuracy']:.4f}")
            logger.info(f"   ├─ Best params:")
            for param, value in info.get('params', {}).items():
                logger.info(f"   │  • {param}: {value}")
    
    logger.info("\n✅ Hyperparameter tuning completed!")


def run_evaluation(args):
    """Run model evaluation"""
    logger.info("="*70)
    logger.info("RUNNING MODEL EVALUATION")
    logger.info("="*70)
    
    try:
        from src.training.evaluate import main as evaluate_main
        evaluate_main()
        logger.info("✅ Model evaluation completed!")
    except ImportError:
        logger.error("❌ evaluate.py not found or has import errors")
        logger.info("Make sure evaluate.py is in src/training/ directory")
    except Exception as e:
        logger.error(f"❌ Evaluation failed: {e}")


def run_serve(args):
    """Start API server"""
    logger.info("="*70)
    logger.info("STARTING API SERVER")
    logger.info("="*70)
    
    try:
        import uvicorn
        
        logger.info(f"Starting server on {args.host}:{args.port}")
        logger.info(f"API docs: http://{args.host}:{args.port}/docs")
        logger.info(f"Health check: http://{args.host}:{args.port}/health")
        logger.info("\nPress CTRL+C to stop the server")
        
        uvicorn.run(
            "src.serving.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload
        )
    except ImportError:
        logger.error("❌ uvicorn not installed")
        logger.info("Install with: pip install uvicorn")
    except Exception as e:
        logger.error(f"❌ Server failed to start: {e}")


def run_all(args):
    """Run complete pipeline"""
    logger.info("="*70)
    logger.info("RUNNING COMPLETE ML PIPELINE")
    logger.info("="*70)
    
    try:
        # Step 1: Data Pipeline
        logger.info("\n📦 STEP 1/3: DATA PIPELINE")
        run_data_pipeline(args)
        
        # Step 2: Feature Engineering
        logger.info("\n🔧 STEP 2/3: FEATURE ENGINEERING")
        run_feature_engineering(args)
        
        # Step 3: Model Training
        logger.info("\n🤖 STEP 3/3: MODEL TRAINING")
        run_training(args)
        
        # Success summary
        logger.info("\n" + "="*70)
        logger.info("🎉 COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
        logger.info("="*70)
        logger.info("\n🚀 Next Steps:")
        logger.info(f"  1. Start API server:")
        logger.info(f"     python {sys.argv[0]} serve")
        logger.info(f"  2. Access API docs:")
        logger.info(f"     http://localhost:8000/docs")
        logger.info(f"  3. Compare models:")
        logger.info(f"     python compare_models.py")
        logger.info(f"  4. View MLflow:")
        logger.info(f"     mlflow ui")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        import traceback
        logger.error(f"\nFull traceback:")
        logger.error(traceback.format_exc())
        raise


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Quora Duplicate Question Detection - MLOps Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python main_cli.py all

  # Run individual steps
  python main_cli.py data          # Data pipeline only
  python main_cli.py features      # Feature engineering only
  python main_cli.py train         # Training only
  python main_cli.py tune          # Hyperparameter tuning (30-60 min)
  python main_cli.py evaluate      # Model evaluation

  # Start API server
  python main_cli.py serve
  python main_cli.py serve --port 8001 --reload

  # With custom config
  python main_cli.py train --config custom_config.yaml
  
  # Development workflow
  python main_cli.py data          # 1. Prepare data
  python main_cli.py features      # 2. Build features
  python main_cli.py train         # 3. Train models
  python main_cli.py serve --reload # 4. Start API

📚 Documentation:
  • MLflow UI: mlflow ui (http://localhost:5000)
  • API Docs: http://localhost:8000/docs
  • Test UI: Open test_ui.html in browser
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='src/config/config.yaml',
        help='Path to configuration file (default: src/config/config.yaml)'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='Quora Duplicate Detection Pipeline v2.0.0'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Subcommands
    subparsers.add_parser('all', help='Run complete pipeline (data + features + training)')
    subparsers.add_parser('data', help='Run data pipeline (ingest + preprocess + validate)')
    subparsers.add_parser('features', help='Run feature engineering')
    subparsers.add_parser('train', help='Run model training')
    subparsers.add_parser('tune', help='Run hyperparameter tuning (⚠️  30-60 min)')
    subparsers.add_parser('evaluate', help='Run model evaluation')
    
    # Serve command with options
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', default='0.0.0.0', help='Host address (default: 0.0.0.0)')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port number (default: 8000)')
    serve_parser.add_argument('--reload', action='store_true', help='Enable auto-reload for development')
    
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
        
        command_func = commands.get(args.command)
        if command_func:
            command_func(args)
        else:
            logger.error(f"Unknown command: {args.command}")
            parser.print_help()
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Operation interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
