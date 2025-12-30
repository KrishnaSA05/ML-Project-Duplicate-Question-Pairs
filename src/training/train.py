"""
Model Training Module
Trains RandomForest, XGBoost, LightGBM, and CatBoost models with MLflow tracking
UPDATED: Now includes LightGBM and CatBoost training
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import mlflow
import mlflow.sklearn
import mlflow.xgboost

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger
from src.models.model_registry import save_model, save_best_model_as_default

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_features(config: dict):
    """
    Load feature data

    Args:
        config: Configuration dictionary

    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info("Loading features...")
    features_path = config['paths']['features_data']
    df = pd.read_csv(features_path)
    logger.info(f"Features loaded. Shape: {df.shape}")

    # Separate features and target
    target_col = config['training']['target_column']
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in features")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")
    logger.info(f"Target distribution:\n{y.value_counts()}")

    # Train-test split
    test_size = config['data']['test_size']
    random_state = config['data']['random_state']
    stratify_flag = config['data'].get('stratify', True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify_flag else None
    )

    logger.info(f"Train set: {X_train.shape}")
    logger.info(f"Test set: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def train_random_forest(X_train, y_train, config: dict, mlflow_run=None):
    """
    Train Random Forest model

    Args:
        X_train: Training features
        y_train: Training labels
        config: Configuration dictionary
        mlflow_run: MLflow run context (optional)

    Returns:
        Trained model
    """
    logger.info("="*60)
    logger.info("Training Random Forest Classifier")
    logger.info("="*60)

    rf_config = config['models']['random_forest']

    # Create model
    model = RandomForestClassifier(
        n_estimators=rf_config['n_estimators'],
        max_depth=rf_config['max_depth'],
        min_samples_split=rf_config['min_samples_split'],
        min_samples_leaf=rf_config['min_samples_leaf'],
        random_state=rf_config['random_state'],
        n_jobs=rf_config['n_jobs'],
        verbose=1 if config['training']['verbose'] else 0
    )

    # Log parameters to MLflow
    if mlflow_run:
        mlflow.log_params({
            'model_type': 'RandomForest',
            'n_estimators': rf_config['n_estimators'],
            'max_depth': rf_config['max_depth'],
            'min_samples_split': rf_config['min_samples_split'],
            'min_samples_leaf': rf_config['min_samples_leaf']
        })

    # Train model
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training completed ✓")

    return model


def train_xgboost(X_train, y_train, config: dict, mlflow_run=None):
    """
    Train XGBoost model

    Args:
        X_train: Training features
        y_train: Training labels
        config: Configuration dictionary
        mlflow_run: MLflow run context (optional)

    Returns:
        Trained model
    """
    logger.info("="*60)
    logger.info("Training XGBoost Classifier")
    logger.info("="*60)

    xgb_config = config['models']['xgboost']

    # Create model
    model = XGBClassifier(
        n_estimators=xgb_config['n_estimators'],
        max_depth=xgb_config['max_depth'],
        learning_rate=xgb_config['learning_rate'],
        subsample=xgb_config['subsample'],
        colsample_bytree=xgb_config['colsample_bytree'],
        random_state=xgb_config['random_state'],
        n_jobs=xgb_config['n_jobs'],
        verbosity=1 if config['training']['verbose'] else 0
    )

    # Log parameters to MLflow
    if mlflow_run:
        mlflow.log_params({
            'model_type': 'XGBoost',
            'n_estimators': xgb_config['n_estimators'],
            'max_depth': xgb_config['max_depth'],
            'learning_rate': xgb_config['learning_rate'],
            'subsample': xgb_config['subsample'],
            'colsample_bytree': xgb_config['colsample_bytree']
        })

    # Train model
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training completed ✓")

    return model


def train_lightgbm(X_train, y_train, config: dict, mlflow_run=None):
    """
    Train LightGBM model

    Args:
        X_train: Training features
        y_train: Training labels
        config: Configuration dictionary
        mlflow_run: MLflow run context (optional)

    Returns:
        Trained model
    """
    logger.info("="*60)
    logger.info("Training LightGBM Classifier")
    logger.info("="*60)

    lgbm_config = config['models']['lightgbm']

    # Create model
    model = LGBMClassifier(
        n_estimators=lgbm_config['n_estimators'],
        max_depth=lgbm_config['max_depth'],
        learning_rate=lgbm_config['learning_rate'],
        num_leaves=lgbm_config['num_leaves'],
        subsample=lgbm_config['subsample'],
        colsample_bytree=lgbm_config['colsample_bytree'],
        random_state=lgbm_config['random_state'],
        n_jobs=lgbm_config['n_jobs'],
        verbose=lgbm_config['verbose']
    )

    # Log parameters to MLflow
    if mlflow_run:
        mlflow.log_params({
            'model_type': 'LightGBM',
            'n_estimators': lgbm_config['n_estimators'],
            'max_depth': lgbm_config['max_depth'],
            'learning_rate': lgbm_config['learning_rate'],
            'num_leaves': lgbm_config['num_leaves'],
            'subsample': lgbm_config['subsample'],
            'colsample_bytree': lgbm_config['colsample_bytree']
        })

    # Train model
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training completed ✓")

    return model


def train_catboost(X_train, y_train, config: dict, mlflow_run=None):
    """
    Train CatBoost model

    Args:
        X_train: Training features
        y_train: Training labels
        config: Configuration dictionary
        mlflow_run: MLflow run context (optional)

    Returns:
        Trained model
    """
    logger.info("="*60)
    logger.info("Training CatBoost Classifier")
    logger.info("="*60)

    cat_config = config['models']['catboost']

    # Create model
    model = CatBoostClassifier(
        iterations=cat_config['iterations'],
        depth=cat_config['depth'],
        learning_rate=cat_config['learning_rate'],
        random_state=cat_config['random_state'],
        verbose=cat_config['verbose'],
        thread_count=cat_config['thread_count']
    )

    # Log parameters to MLflow
    if mlflow_run:
        mlflow.log_params({
            'model_type': 'CatBoost',
            'iterations': cat_config['iterations'],
            'depth': cat_config['depth'],
            'learning_rate': cat_config['learning_rate']
        })

    # Train model
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training completed ✓")

    return model


def train_models(config_path: str = "src/config/config.yaml"):
    """
    Main training pipeline - trains all enabled models
    UPDATED: Now includes LightGBM and CatBoost

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary of trained models
    """
    try:
        # Load configuration
        config = load_config(config_path)

        # Setup MLflow
        mlflow_config = config['mlflow']
        mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
        mlflow.set_experiment(mlflow_config['experiment_name'])

        # Load features
        X_train, X_test, y_train, y_test = load_features(config)

        trained_models = {}

        # Train Random Forest
        if config['models']['random_forest']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_random_forest") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                model_rf = train_random_forest(X_train, y_train, config, mlflow_run=run)

                # Evaluate on test set
                from src.training.evaluate import evaluate_model
                metrics = evaluate_model(model_rf, X_test, y_test, "RandomForest")

                # Log metrics to MLflow
                mlflow.log_metrics(metrics)

                # Log model to MLflow
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(model_rf, "model")

                # Save model
                model_path = save_model(model_rf, 'random_forest', metrics, config_path)

                trained_models['random_forest'] = {
                    'model': model_rf,
                    'metrics': metrics,
                    'path': model_path
                }

                logger.info(f"Random Forest Accuracy: {metrics['accuracy']:.4f}")

        # Train XGBoost
        if config['models']['xgboost']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_xgboost") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                model_xgb = train_xgboost(X_train, y_train, config, mlflow_run=run)

                # Evaluate on test set
                from src.training.evaluate import evaluate_model
                metrics = evaluate_model(model_xgb, X_test, y_test, "XGBoost")

                # Log metrics to MLflow
                mlflow.log_metrics(metrics)

                # Log model to MLflow
                if mlflow_config['log_models']:
                    mlflow.xgboost.log_model(model_xgb, "model")

                # Save model
                model_path = save_model(model_xgb, 'xgboost', metrics, config_path)

                trained_models['xgboost'] = {
                    'model': model_xgb,
                    'metrics': metrics,
                    'path': model_path
                }

                logger.info(f"XGBoost Accuracy: {metrics['accuracy']:.4f}")

        # Train LightGBM
        if config['models']['lightgbm']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_lightgbm") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                model_lgbm = train_lightgbm(X_train, y_train, config, mlflow_run=run)

                # Evaluate on test set
                from src.training.evaluate import evaluate_model
                metrics = evaluate_model(model_lgbm, X_test, y_test, "LightGBM")

                # Log metrics to MLflow
                mlflow.log_metrics(metrics)

                # Log model to MLflow
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(model_lgbm, "model")

                # Save model
                model_path = save_model(model_lgbm, 'lightgbm', metrics, config_path)

                trained_models['lightgbm'] = {
                    'model': model_lgbm,
                    'metrics': metrics,
                    'path': model_path
                }

                logger.info(f"LightGBM Accuracy: {metrics['accuracy']:.4f}")

        # Train CatBoost
        if config['models']['catboost']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_catboost") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                model_cat = train_catboost(X_train, y_train, config, mlflow_run=run)

                # Evaluate on test set
                from src.training.evaluate import evaluate_model
                metrics = evaluate_model(model_cat, X_test, y_test, "CatBoost")

                # Log metrics to MLflow
                mlflow.log_metrics(metrics)

                # Log model to MLflow
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(model_cat, "model")

                # Save model
                model_path = save_model(model_cat, 'catboost', metrics, config_path)

                trained_models['catboost'] = {
                    'model': model_cat,
                    'metrics': metrics,
                    'path': model_path
                }

                logger.info(f"CatBoost Accuracy: {metrics['accuracy']:.4f}")

        # Determine best model
        if trained_models:
            best_model_name = max(trained_models.keys(),
                                 key=lambda k: trained_models[k]['metrics']['accuracy'])
            best_model_info = trained_models[best_model_name]

            logger.info("="*60)
            logger.info(f"Best Model: {best_model_name.upper()}")
            logger.info(f"Accuracy: {best_model_info['metrics']['accuracy']:.4f}")
            logger.info("="*60)

            # Save best model as default for API
            save_best_model_as_default(best_model_info['path'], config_path)

        return trained_models

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*70)
        logger.info("STARTING MODEL TRAINING PIPELINE")
        logger.info("="*70)

        trained_models = train_models()

        logger.info("\n" + "="*70)
        logger.info("TRAINING SUMMARY")
        logger.info("="*70)

        for model_name, info in trained_models.items():
            logger.info(f"\n{model_name.upper()}:")
            logger.info(f"  Path: {info['path']}")
            logger.info(f"  Metrics:")
            for metric, value in info['metrics'].items():
                logger.info(f"    {metric}: {value:.4f}")

        logger.info("\n" + "="*70)
        logger.info("MODEL TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*70)

    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
