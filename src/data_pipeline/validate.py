"""
Data validation module
Performs quality checks on processed data
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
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


def check_missing_values(df: pd.DataFrame) -> dict:
    """
    Check for missing values in the dataset

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with missing value statistics
    """
    logger.info("Checking for missing values...")

    missing_stats = {}
    for col in df.columns:
        null_count = df[col].isnull().sum()
        null_pct = (null_count / len(df)) * 100

        if null_count > 0:
            missing_stats[col] = {
                'count': null_count,
                'percentage': null_pct
            }
            logger.warning(f"{col}: {null_count} missing values ({null_pct:.2f}%)")

    if not missing_stats:
        logger.info("No missing values found ✓")

    return missing_stats


def check_duplicate_rows(df: pd.DataFrame) -> int:
    """
    Check for duplicate rows in the dataset

    Args:
        df: Input DataFrame

    Returns:
        Number of duplicate rows
    """
    logger.info("Checking for duplicate rows...")

    duplicates = df.duplicated().sum()

    if duplicates > 0:
        logger.warning(f"Found {duplicates} duplicate rows")
    else:
        logger.info("No duplicate rows found ✓")

    return duplicates


def check_empty_questions(df: pd.DataFrame) -> dict:
    """
    Check for empty questions after preprocessing

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with empty question statistics
    """
    logger.info("Checking for empty questions...")

    empty_stats = {}

    # Check question1
    empty_q1 = (df['question1'].str.len() == 0).sum()
    if empty_q1 > 0:
        empty_stats['question1'] = empty_q1
        logger.warning(f"Found {empty_q1} empty questions in question1")

    # Check question2
    empty_q2 = (df['question2'].str.len() == 0).sum()
    if empty_q2 > 0:
        empty_stats['question2'] = empty_q2
        logger.warning(f"Found {empty_q2} empty questions in question2")

    if not empty_stats:
        logger.info("No empty questions found ✓")

    return empty_stats


def check_class_distribution(df: pd.DataFrame) -> dict:
    """
    Check class distribution for is_duplicate column

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with class distribution statistics
    """
    logger.info("Checking class distribution...")

    class_dist = df['is_duplicate'].value_counts()
    class_pct = df['is_duplicate'].value_counts(normalize=True) * 100

    distribution = {
        'counts': class_dist.to_dict(),
        'percentages': class_pct.to_dict()
    }

    logger.info(f"Class 0 (Not Duplicate): {class_dist.get(0, 0)} ({class_pct.get(0, 0):.2f}%)")
    logger.info(f"Class 1 (Duplicate): {class_dist.get(1, 0)} ({class_pct.get(1, 0):.2f}%)")

    # Check for class imbalance
    imbalance_ratio = class_dist.max() / class_dist.min()
    if imbalance_ratio > 2:
        logger.warning(f"Class imbalance detected. Ratio: {imbalance_ratio:.2f}")
    else:
        logger.info("Classes are reasonably balanced ✓")

    return distribution


def check_data_types(df: pd.DataFrame) -> dict:
    """
    Check data types of all columns

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with data type information
    """
    logger.info("Checking data types...")

    dtypes = df.dtypes.to_dict()

    for col, dtype in dtypes.items():
        logger.info(f"{col}: {dtype}")

    # Check if is_duplicate is numeric
    if df['is_duplicate'].dtype not in ['int64', 'float64', 'bool']:
        logger.error(f"is_duplicate should be numeric, found: {df['is_duplicate'].dtype}")
        return {'error': 'Invalid is_duplicate dtype'}

    logger.info("Data types are valid ✓")
    return dtypes


def check_question_lengths(df: pd.DataFrame) -> dict:
    """
    Check statistics about question lengths

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with length statistics
    """
    logger.info("Analyzing question lengths...")

    q1_lengths = df['question1'].str.len()
    q2_lengths = df['question2'].str.len()

    stats = {
        'question1': {
            'mean': q1_lengths.mean(),
            'median': q1_lengths.median(),
            'min': q1_lengths.min(),
            'max': q1_lengths.max(),
            'std': q1_lengths.std()
        },
        'question2': {
            'mean': q2_lengths.mean(),
            'median': q2_lengths.median(),
            'min': q2_lengths.min(),
            'max': q2_lengths.max(),
            'std': q2_lengths.std()
        }
    }

    logger.info(f"Question1 - Mean: {stats['question1']['mean']:.2f}, "
                f"Median: {stats['question1']['median']:.2f}, "
                f"Range: [{stats['question1']['min']}, {stats['question1']['max']}]")

    logger.info(f"Question2 - Mean: {stats['question2']['mean']:.2f}, "
                f"Median: {stats['question2']['median']:.2f}, "
                f"Range: [{stats['question2']['min']}, {stats['question2']['max']}]")

    return stats


def validate_data(df: pd.DataFrame) -> dict:
    """
    Perform comprehensive data validation

    Args:
        df: Input DataFrame

    Returns:
        Dictionary with all validation results
    """
    logger.info("="*60)
    logger.info("Starting Data Validation")
    logger.info("="*60)

    validation_results = {}

    # Basic info
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")

    # Run all validation checks
    validation_results['missing_values'] = check_missing_values(df)
    validation_results['duplicate_rows'] = check_duplicate_rows(df)
    validation_results['empty_questions'] = check_empty_questions(df)
    validation_results['class_distribution'] = check_class_distribution(df)
    validation_results['data_types'] = check_data_types(df)
    validation_results['length_statistics'] = check_question_lengths(df)

    # Summary
    logger.info("="*60)
    logger.info("Data Validation Summary")
    logger.info("="*60)

    issues_found = []
    if validation_results['missing_values']:
        issues_found.append("Missing values detected")
    if validation_results['duplicate_rows'] > 0:
        issues_found.append("Duplicate rows detected")
    if validation_results['empty_questions']:
        issues_found.append("Empty questions detected")

    if issues_found:
        logger.warning(f"Issues found: {', '.join(issues_found)}")
    else:
        logger.info("All validation checks passed ✓")

    logger.info("="*60)

    return validation_results


def save_validation_report(validation_results: dict, output_path: str = "data/validation/validation_report.txt"):
    """
    Save validation report to file

    Args:
        validation_results: Dictionary with validation results
        output_path: Output file path
    """
    try:
        # Create directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DATA VALIDATION REPORT\n")
            f.write("="*60 + "\n\n")

            # Write each section
            for key, value in validation_results.items():
                f.write(f"\n{key.upper()}:\n")
                f.write(f"{value}\n")
                f.write("-"*60 + "\n")

        logger.info(f"Validation report saved to {output_path}")

    except Exception as e:
        logger.error(f"Error saving validation report: {e}")


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*60)
        logger.info("Starting Data Validation Pipeline")
        logger.info("="*60)

        # Load configuration
        config = load_config()
        processed_data_path = config['paths']['processed_data']

        # Load processed data
        logger.info(f"Loading processed data from {processed_data_path}")
        df = pd.read_csv(processed_data_path)

        # Validate data
        validation_results = validate_data(df)

        # Save validation report
        save_validation_report(validation_results)

        logger.info("="*60)
        logger.info("Data Validation Pipeline Completed Successfully! ✓")
        logger.info("="*60)

        return validation_results

    except Exception as e:
        logger.error(f"Validation pipeline failed: {e}")
        raise


if __name__ == "__main__":
    results = main()
