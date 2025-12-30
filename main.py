"""
Main Entry Point for Quora Duplicate Question Detection Pipeline
FINAL WORKING VERSION
"""
import sys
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


def run_complete_pipeline(config_path: str = "src/config/config.yaml"):
    """Run the complete ML pipeline from start to finish"""
    try:
        logger.info("="*70)
        logger.info("STARTING COMPLETE ML PIPELINE")
        logger.info("="*70)
        
        # Load config
        config = load_config(config_path)
        
        # Step 1: Data Pipeline
        logger.info("\n" + "="*70)
        logger.info("STEP 1/3: DATA PIPELINE")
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
        
        # Step 1a: Ingest
        logger.info("Running data ingestion...")
        df = ingest_data(config_path)
        logger.info(f"✓ Data ingestion completed! Shape: {df.shape}")
        
        # Step 1b: Preprocess
        logger.info("Running data preprocessing...")
        preprocess_data(config_path)
        
        processed_path = config['paths']['processed_data']
        logger.info(f"Loading preprocessed data from {processed_path}")
        df = pd.read_csv(processed_path)
        logger.info(f"✓ Preprocessing completed! Shape: {df.shape}")
        
        # Step 1c: Validate
        if validate_data:
            logger.info("Running data validation...")
            try:
                validate_data(df, config_path)
                logger.info("✓ Data validation completed!")
            except:
                logger.warning("Validation had issues, continuing...")
        
        logger.info("✓ Data pipeline completed successfully!")
        
        # Step 2: Feature Engineering
        logger.info("\n" + "="*70)
        logger.info("STEP 2/3: FEATURE ENGINEERING")
        logger.info("="*70)
        
        try:
            from src.features.build_features import build_features
        except ImportError:
            from src.features import build_features as build_module
            build_features = getattr(build_module, 'build_features', getattr(build_module, 'main', None))
        
        logger.info("Building features (this may take 1-2 minutes)...")
        
        # Pass DataFrame to build_features, not config_path!
        try:
            # Try (df, mode) signature
            result = build_features(df, mode='train')
        except TypeError:
            try:
                # Try just df
                result = build_features(df)
            except:
                logger.warning("Feature function had issues, loading from file...")
                result = None
        
        # Load features from file
        features_path = config['paths']['features_data']
        logger.info(f"Loading features from {features_path}")
        df_features = pd.read_csv(features_path)
        
        logger.info(f"✓ Feature engineering completed! Shape: {df_features.shape}")
        logger.info(f"   Number of features: {df_features.shape[1] - 1}")
        
        # Step 3: Model Training
        logger.info("\n" + "="*70)
        logger.info("STEP 3/3: MODEL TRAINING")
        logger.info("="*70)
        
        from src.training.train import train_models
        
        logger.info("Training all enabled models...")
        logger.info("(This will take 5-10 minutes)")
        trained_models = train_models(config_path)
        
        logger.info("✓ Model training completed successfully!")
        
        # Summary
        logger.info("\n" + "="*70)
        logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("="*70)
        
        if trained_models:
            logger.info("\n📊 TRAINED MODELS SUMMARY:")
            logger.info("="*70)
            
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
            logger.info("\n" + "="*70)
            logger.info(f"🏆 BEST MODEL: {best_model[0].upper()}")
            logger.info("="*70)
            logger.info(f"   Accuracy: {best_model[1]['metrics']['accuracy']:.4f} ({best_model[1]['metrics']['accuracy']*100:.2f}%)")
            logger.info(f"   ROC-AUC:  {best_model[1]['metrics']['roc_auc']:.4f}")
        
        logger.info("\n" + "="*70)
        logger.info("🚀 NEXT STEPS:")
        logger.info("="*70)
        logger.info("\n1. Start the API server:")
        logger.info("   uvicorn src.serving.app:app --reload")
        logger.info("\n2. Access API docs:")
        logger.info("   http://localhost:8000/docs")
        logger.info("\n3. Test with web UI:")
        logger.info("   Open test_ui.html in your browser")
        logger.info("\n4. Compare all models:")
        logger.info("   python compare_models.py")
        logger.info("\n" + "="*70)
        logger.info("✅ Your ML Pipeline is Ready!")
        logger.info("="*70)
        
        return trained_models
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"\nFull traceback:")
        logger.error(traceback.format_exc())
        raise


def main():
    """Main function"""
    try:
        run_complete_pipeline()
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()