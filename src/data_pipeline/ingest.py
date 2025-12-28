"""
Data ingestion module
Handles loading and sampling of raw data
"""
import pandas as pd
import yaml
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        raise


def load_raw_data(file_path: str) -> pd.DataFrame:
    """
    Load raw data from CSV file

    Args:
        file_path: Path to raw CSV file

    Returns:
        DataFrame with raw data
    """
    try:
        logger.info(f"Loading raw data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Raw data loaded successfully. Shape: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")
        return df
    except Exception as e:
        logger.error(f"Error loading raw data: {e}")
        raise


def sample_data(df: pd.DataFrame, sample_size: int, random_state: int = 42) -> pd.DataFrame:
    """
    Sample data from the original dataset

    Args:
        df: Input DataFrame
        sample_size: Number of rows to sample
        random_state: Random seed for reproducibility

    Returns:
        Sampled DataFrame
    """
    try:
        if sample_size >= len(df):
            logger.warning(f"Sample size {sample_size} >= dataset size {len(df)}. Returning full dataset.")
            return df

        logger.info(f"Sampling {sample_size} rows with random_state={random_state}")
        sampled_df = df.sample(n=sample_size, random_state=random_state)
        logger.info(f"Sampled data shape: {sampled_df.shape}")

        # Log class distribution if target column exists
        if 'is_duplicate' in sampled_df.columns:
            class_dist = sampled_df['is_duplicate'].value_counts()
            logger.info(f"Class distribution:\n{class_dist}")
            logger.info(f"Duplicate ratio: {class_dist[1] / len(sampled_df):.2%}")

        return sampled_df
    except Exception as e:
        logger.error(f"Error sampling data: {e}")
        raise


def validate_raw_data(df: pd.DataFrame) -> bool:
    """
    Validate raw data structure

    Args:
        df: Input DataFrame

    Returns:
        True if validation passes
    """
    required_columns = ['id', 'qid1', 'qid2', 'question1', 'question2', 'is_duplicate']

    try:
        # Check required columns
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns: {missing_cols}")
            return False

        # Check for null values in critical columns
        null_counts = df[['question1', 'question2', 'is_duplicate']].isnull().sum()
        if null_counts.sum() > 0:
            logger.warning(f"Null values found:\n{null_counts}")

        # Check data types
        if df['is_duplicate'].dtype not in ['int64', 'float64', 'bool']:
            logger.error(f"Invalid dtype for is_duplicate: {df['is_duplicate'].dtype}")
            return False

        logger.info("Raw data validation passed ✓")
        return True
    except Exception as e:
        logger.error(f"Error validating raw data: {e}")
        return False


def ingest_data(config_path: str = "src/config/config.yaml") -> pd.DataFrame:
    """
    Main ingestion function - orchestrates the data loading pipeline

    Args:
        config_path: Path to configuration file

    Returns:
        Sampled and validated DataFrame
    """
    # Load configuration
    config = load_config(config_path)

    # Extract parameters
    raw_data_path = config['paths']['raw_data']
    sample_size = config['data']['sample_size']
    random_state = config['data']['random_state']

    # Load raw data
    df = load_raw_data(raw_data_path)

    # Validate raw data
    if not validate_raw_data(df):
        raise ValueError("Raw data validation failed")

    # Sample data
    sampled_df = sample_data(df, sample_size, random_state)

    logger.info("Data ingestion completed successfully ✓")
    return sampled_df


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*60)
        logger.info("Starting Data Ingestion Pipeline")
        logger.info("="*60)

        # Ingest data
        df = ingest_data()

        # Save for next stage (optional, can be done in main pipeline)
        logger.info(f"Final dataset shape: {df.shape}")
        logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        logger.info("="*60)
        logger.info("Data Ingestion Pipeline Completed Successfully! ✓")
        logger.info("="*60)

        return df

    except Exception as e:
        logger.error(f"Data ingestion pipeline failed: {e}")
        raise


if __name__ == "__main__":
    df = main()
    print(f"\nIngested data shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
