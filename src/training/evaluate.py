"""
Model Evaluation Module
Calculates comprehensive metrics and generates reports
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import sys
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def evaluate_model(model, X_test, y_test, model_name: str = "Model"):
    """
    Evaluate model and return comprehensive metrics

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model for logging

    Returns:
        Dictionary of metrics
    """
    logger.info(f"\nEvaluating {model_name}...")

    # Predictions
    y_pred = model.predict(X_test)

    # Probabilities (for ROC AUC)
    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    except:
        y_pred_proba = y_pred  # Fallback if predict_proba not available

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='binary'),
        'recall': recall_score(y_test, y_pred, average='binary'),
        'f1': f1_score(y_test, y_pred, average='binary'),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }

    # Log metrics
    logger.info(f"\n{model_name} Evaluation Metrics:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1 Score:  {metrics['f1']:.4f}")
    logger.info(f"  ROC AUC:   {metrics['roc_auc']:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  TN: {cm[0][0]:<6} FP: {cm[0][1]:<6}")
    logger.info(f"  FN: {cm[1][0]:<6} TP: {cm[1][1]:<6}")

    return metrics


def generate_classification_report(model, X_test, y_test, model_name: str = "Model"):
    """
    Generate detailed classification report

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model

    Returns:
        Classification report as string
    """
    logger.info(f"\nGenerating classification report for {model_name}...")

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=['Not Duplicate', 'Duplicate'])

    logger.info(f"\n{report}")

    return report


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "Model", save_path: str = None):
    """
    Plot and save confusion matrix

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
        save_path: Path to save plot (optional)
    """
    try:
        logger.info(f"\nGenerating confusion matrix plot for {model_name}...")

        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Duplicate', 'Duplicate'],
                   yticklabels=['Not Duplicate', 'Duplicate'])
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")

        plt.close()

    except Exception as e:
        logger.warning(f"Could not generate confusion matrix plot: {e}")


def compare_models(models_dict: dict, X_test, y_test):
    """
    Compare multiple models

    Args:
        models_dict: Dictionary of {model_name: model}
        X_test: Test features
        y_test: Test labels

    Returns:
        DataFrame with comparison metrics
    """
    logger.info("\n" + "="*60)
    logger.info("MODEL COMPARISON")
    logger.info("="*60)

    results = []

    for model_name, model in models_dict.items():
        metrics = evaluate_model(model, X_test, y_test, model_name)
        metrics['model'] = model_name
        results.append(metrics)

    # Create comparison DataFrame
    df_comparison = pd.DataFrame(results)
    df_comparison = df_comparison[['model', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']]

    logger.info(f"\n{df_comparison.to_string(index=False)}")

    return df_comparison


def evaluate_saved_model(model_path: str, config_path: str = "src/config/config.yaml"):
    """
    Evaluate a saved model

    Args:
        model_path: Path to saved model
        config_path: Path to configuration file

    Returns:
        Dictionary of metrics
    """
    try:
        from src.models.model_registry import load_model
        from src.training.train import load_features

        # Load model
        model = load_model(model_path)

        # Load config
        config = load_config(config_path)

        # Load test data
        _, X_test, _, y_test = load_features(config)

        # Evaluate
        model_name = Path(model_path).stem
        metrics = evaluate_model(model, X_test, y_test, model_name)

        return metrics

    except Exception as e:
        logger.error(f"Error evaluating saved model: {e}")
        raise


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*60)
        logger.info("MODEL EVALUATION")
        logger.info("="*60)

        # Load best models and evaluate
        from src.models.model_registry import get_best_model
        from src.training.train import load_features

        config = load_config()
        _, X_test, _, y_test = load_features(config)

        # Evaluate best Random Forest
        rf_path, rf_model = get_best_model('random_forest')
        if rf_model:
            evaluate_model(rf_model, X_test, y_test, "Random Forest")
            generate_classification_report(rf_model, X_test, y_test, "Random Forest")

        # Evaluate best XGBoost
        xgb_path, xgb_model = get_best_model('xgboost')
        if xgb_model:
            evaluate_model(xgb_model, X_test, y_test, "XGBoost")
            generate_classification_report(xgb_model, X_test, y_test, "XGBoost")

        # Compare models
        if rf_model and xgb_model:
            compare_models({
                'RandomForest': rf_model,
                'XGBoost': xgb_model
            }, X_test, y_test)

        logger.info("="*60)
        logger.info("✅ EVALUATION COMPLETED")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()
