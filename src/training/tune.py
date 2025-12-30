"""
Hyperparameter Tuning Module
Performs hyperparameter optimization for models
UPDATED: Now includes LightGBM and CatBoost tuning
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import sys
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger
from src.models.model_registry import save_model, save_best_model_as_default
from src.training.evaluate import evaluate_model

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def tune_random_forest(X_train, y_train, X_test, y_test, config: dict):
    """
    Tune Random Forest hyperparameters

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        config: Configuration dictionary

    Returns:
        Best model, best parameters, best score
    """
    logger.info("="*60)
    logger.info("Tuning Random Forest Hyperparameters")
    logger.info("="*60)

    tuning_config = config['tuning']
    rf_params = tuning_config['random_forest_params']

    # Base model
    base_model = RandomForestClassifier(
        random_state=config['models']['random_forest']['random_state'],
        n_jobs=-1
    )

    # Setup search
    if tuning_config['method'] == 'grid_search':
        logger.info("Using Grid Search CV...")
        search = GridSearchCV(
            base_model,
            rf_params,
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )
    else:  # random_search
        logger.info("Using Randomized Search CV...")
        search = RandomizedSearchCV(
            base_model,
            rf_params,
            n_iter=tuning_config['n_iter'],
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2,
            random_state=config['models']['random_forest']['random_state']
        )

    # Perform search
    logger.info("Starting hyperparameter search...")
    search.fit(X_train, y_train)

    # Best model
    best_model = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    logger.info(f"\nBest CV Score: {best_score:.4f}")
    logger.info(f"Best Parameters: {best_params}")

    # Evaluate on test set
    metrics = evaluate_model(best_model, X_test, y_test, "Tuned RandomForest")

    return best_model, best_params, metrics


def tune_xgboost(X_train, y_train, X_test, y_test, config: dict):
    """
    Tune XGBoost hyperparameters

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        config: Configuration dictionary

    Returns:
        Best model, best parameters, best score
    """
    logger.info("="*60)
    logger.info("Tuning XGBoost Hyperparameters")
    logger.info("="*60)

    tuning_config = config['tuning']
    xgb_params = tuning_config['xgboost_params']

    # Base model
    base_model = XGBClassifier(
        random_state=config['models']['xgboost']['random_state'],
        n_jobs=-1
    )

    # Setup search
    if tuning_config['method'] == 'grid_search':
        logger.info("Using Grid Search CV...")
        search = GridSearchCV(
            base_model,
            xgb_params,
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )
    else:  # random_search
        logger.info("Using Randomized Search CV...")
        search = RandomizedSearchCV(
            base_model,
            xgb_params,
            n_iter=tuning_config['n_iter'],
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2,
            random_state=config['models']['xgboost']['random_state']
        )

    # Perform search
    logger.info("Starting hyperparameter search...")
    search.fit(X_train, y_train)

    # Best model
    best_model = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    logger.info(f"\nBest CV Score: {best_score:.4f}")
    logger.info(f"Best Parameters: {best_params}")

    # Evaluate on test set
    metrics = evaluate_model(best_model, X_test, y_test, "Tuned XGBoost")

    return best_model, best_params, metrics


def tune_lightgbm(X_train, y_train, X_test, y_test, config: dict):
    """
    Tune LightGBM hyperparameters

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        config: Configuration dictionary

    Returns:
        Best model, best parameters, best score
    """
    logger.info("="*60)
    logger.info("Tuning LightGBM Hyperparameters")
    logger.info("="*60)

    tuning_config = config['tuning']
    lgbm_params = tuning_config['lightgbm_params']

    # Base model
    base_model = LGBMClassifier(
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    # Setup search
    if tuning_config['method'] == 'grid_search':
        logger.info("Using Grid Search CV...")
        search = GridSearchCV(
            base_model,
            lgbm_params,
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )
    else:  # random_search
        logger.info("Using Randomized Search CV...")
        search = RandomizedSearchCV(
            base_model,
            lgbm_params,
            n_iter=tuning_config['n_iter'],
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2,
            random_state=42
        )

    # Perform search
    logger.info("Starting hyperparameter search...")
    start_time = time.time()
    search.fit(X_train, y_train)
    tuning_time = time.time() - start_time

    # Best model
    best_model = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    logger.info(f"\nTuning completed in {tuning_time:.2f} seconds")
    logger.info(f"Best CV Score: {best_score:.4f}")
    logger.info(f"Best Parameters: {best_params}")

    # Evaluate on test set
    metrics = evaluate_model(best_model, X_test, y_test, "Tuned LightGBM")

    return best_model, best_params, metrics


def tune_catboost(X_train, y_train, X_test, y_test, config: dict):
    """
    Tune CatBoost hyperparameters

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        config: Configuration dictionary

    Returns:
        Best model, best parameters, best score
    """
    logger.info("="*60)
    logger.info("Tuning CatBoost Hyperparameters")
    logger.info("="*60)

    tuning_config = config['tuning']
    cat_params = tuning_config['catboost_params']

    # Base model
    base_model = CatBoostClassifier(
        random_state=42,
        verbose=False,
        thread_count=-1
    )

    # Setup search
    if tuning_config['method'] == 'grid_search':
        logger.info("Using Grid Search CV...")
        search = GridSearchCV(
            base_model,
            cat_params,
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )
    else:  # random_search
        logger.info("Using Randomized Search CV...")
        search = RandomizedSearchCV(
            base_model,
            cat_params,
            n_iter=tuning_config['n_iter'],
            cv=tuning_config['cv_folds'],
            scoring='accuracy',
            n_jobs=-1,
            verbose=2,
            random_state=42
        )

    # Perform search
    logger.info("Starting hyperparameter search...")
    start_time = time.time()
    search.fit(X_train, y_train)
    tuning_time = time.time() - start_time

    # Best model
    best_model = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    logger.info(f"\nTuning completed in {tuning_time:.2f} seconds")
    logger.info(f"Best CV Score: {best_score:.4f}")
    logger.info(f"Best Parameters: {best_params}")

    # Evaluate on test set
    metrics = evaluate_model(best_model, X_test, y_test, "Tuned CatBoost")

    return best_model, best_params, metrics


def tune_models(config_path: str = "src/config/config.yaml"):
    """
    Main tuning pipeline
    UPDATED: Now includes LightGBM and CatBoost

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary of tuned models
    """
    try:
        # Load configuration
        config = load_config(config_path)

        if not config['tuning']['enabled']:
            logger.warning("Hyperparameter tuning is disabled in config.yaml")
            logger.info("Set tuning.enabled = true to run tuning")
            return {}

        # Setup MLflow
        mlflow_config = config['mlflow']
        mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
        mlflow.set_experiment(mlflow_config['experiment_name'])

        # Load features
        from src.training.train import load_features
        X_train, X_test, y_train, y_test = load_features(config)

        tuned_models = {}

        # Tune Random Forest
        if config['models']['random_forest']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_tuned_rf") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                best_model, best_params, metrics = tune_random_forest(
                    X_train, y_train, X_test, y_test, config
                )

                # Log to MLflow
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(best_model, "model")

                # Save model
                model_path = save_model(best_model, 'random_forest_tuned', metrics, config_path)

                tuned_models['random_forest'] = {
                    'model': best_model,
                    'params': best_params,
                    'metrics': metrics,
                    'path': model_path
                }

        # Tune XGBoost
        if config['models']['xgboost']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_tuned_xgb") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                best_model, best_params, metrics = tune_xgboost(
                    X_train, y_train, X_test, y_test, config
                )

                # Log to MLflow
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)
                if mlflow_config['log_models']:
                    mlflow.xgboost.log_model(best_model, "model")

                # Save model
                model_path = save_model(best_model, 'xgboost_tuned', metrics, config_path)

                tuned_models['xgboost'] = {
                    'model': best_model,
                    'params': best_params,
                    'metrics': metrics,
                    'path': model_path
                }

        # Tune LightGBM
        if config['models']['lightgbm']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_tuned_lgbm") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                best_model, best_params, metrics = tune_lightgbm(
                    X_train, y_train, X_test, y_test, config
                )

                # Log to MLflow
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(best_model, "model")

                # Save model
                model_path = save_model(best_model, 'lightgbm_tuned', metrics, config_path)

                tuned_models['lightgbm'] = {
                    'model': best_model,
                    'params': best_params,
                    'metrics': metrics,
                    'path': model_path
                }

        # Tune CatBoost
        if config['models']['catboost']['enabled']:
            with mlflow.start_run(run_name=f"{mlflow_config['run_name_prefix']}_tuned_cat") as run:
                logger.info(f"\nMLflow Run ID: {run.info.run_id}")

                best_model, best_params, metrics = tune_catboost(
                    X_train, y_train, X_test, y_test, config
                )

                # Log to MLflow
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)
                if mlflow_config['log_models']:
                    mlflow.sklearn.log_model(best_model, "model")

                # Save model
                model_path = save_model(best_model, 'catboost_tuned', metrics, config_path)

                tuned_models['catboost'] = {
                    'model': best_model,
                    'params': best_params,
                    'metrics': metrics,
                    'path': model_path
                }

        # Determine best tuned model
        if tuned_models:
            best_model_name = max(tuned_models.keys(),
                                 key=lambda k: tuned_models[k]['metrics']['accuracy'])
            best_model_info = tuned_models[best_model_name]

            logger.info("="*60)
            logger.info(f"Best Tuned Model: {best_model_name.upper()}")
            logger.info(f"Accuracy: {best_model_info['metrics']['accuracy']:.4f}")
            logger.info(f"Best Parameters: {best_model_info['params']}")
            logger.info("="*60)

            # Save as default
            save_best_model_as_default(best_model_info['path'], config_path)

        return tuned_models

    except Exception as e:
        logger.error(f"Tuning pipeline failed: {e}")
        raise


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*70)
        logger.info("STARTING HYPERPARAMETER TUNING PIPELINE")
        logger.info("="*70)

        tuned_models = tune_models()

        if tuned_models:
            logger.info("\n" + "="*70)
            logger.info("TUNING SUMMARY")
            logger.info("="*70)

            for model_name, info in tuned_models.items():
                logger.info(f"\n{model_name.upper()}:")
                logger.info(f"  Best Parameters: {info['params']}")
                logger.info(f"  Metrics:")
                for metric, value in info['metrics'].items():
                    logger.info(f"    {metric}: {value:.4f}")

            logger.info("\n" + "="*70)
            logger.info("✅ HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY!")
            logger.info("="*70)
        else:
            logger.info("\nNo models tuned. Check config.yaml settings.")

    except Exception as e:
        logger.error(f"\n❌ Tuning failed: {e}")
        raise


if __name__ == "__main__":
    main()
