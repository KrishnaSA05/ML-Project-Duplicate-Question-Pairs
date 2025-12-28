"""
Data preprocessing module
Handles text cleaning and preprocessing
"""
import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup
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


def preprocess(q: str) -> str:
    """
    Preprocess individual question text
    Based on the original notebook preprocessing function

    Args:
        q: Question string

    Returns:
        Preprocessed question string
    """
    if pd.isna(q) or not isinstance(q, str):
        return ""

    # Convert to lowercase
    q = str(q).lower().strip()

    # Remove HTML tags using BeautifulSoup
    q = BeautifulSoup(q, 'lxml').get_text()

    # Remove punctuation and special characters
    q = re.sub(r'[^a-zA-Z0-9\s]', '', q)

    # Remove extra whitespaces
    q = re.sub(r'\s+', ' ', q).strip()

    return q


def preprocess_questions(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Apply preprocessing to both question columns

    Args:
        df: Input DataFrame with question1 and question2
        config: Configuration dictionary

    Returns:
        DataFrame with preprocessed questions
    """
    try:
        logger.info("Starting question preprocessing...")

        # Make a copy to avoid modifying original
        df_processed = df.copy()

        # Check for null values before preprocessing
        null_q1 = df_processed['question1'].isnull().sum()
        null_q2 = df_processed['question2'].isnull().sum()

        if null_q1 > 0:
            logger.warning(f"Found {null_q1} null values in question1. Filling with empty strings.")
            df_processed['question1'] = df_processed['question1'].fillna("")

        if null_q2 > 0:
            logger.warning(f"Found {null_q2} null values in question2. Filling with empty strings.")
            df_processed['question2'] = df_processed['question2'].fillna("")

        # Apply preprocessing to question1
        logger.info("Preprocessing question1...")
        df_processed['question1'] = df_processed['question1'].apply(preprocess)

        # Apply preprocessing to question2
        logger.info("Preprocessing question2...")
        df_processed['question2'] = df_processed['question2'].apply(preprocess)

        # Log some statistics
        avg_len_q1 = df_processed['question1'].str.len().mean()
        avg_len_q2 = df_processed['question2'].str.len().mean()

        logger.info(f"Average question1 length: {avg_len_q1:.2f} characters")
        logger.info(f"Average question2 length: {avg_len_q2:.2f} characters")

        # Check if any questions became empty after preprocessing
        empty_q1 = (df_processed['question1'].str.len() == 0).sum()
        empty_q2 = (df_processed['question2'].str.len() == 0).sum()

        if empty_q1 > 0:
            logger.warning(f"{empty_q1} questions in question1 became empty after preprocessing")
        if empty_q2 > 0:
            logger.warning(f"{empty_q2} questions in question2 became empty after preprocessing")

        logger.info("Question preprocessing completed ✓")
        return df_processed

    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise


def save_processed_data(df: pd.DataFrame, output_path: str):
    """
    Save preprocessed data to CSV

    Args:
        df: Preprocessed DataFrame
        output_path: Output file path
    """
    try:
        # Create directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving preprocessed data to {output_path}")
        df.to_csv(output_path, index=False)
        logger.info(f"Preprocessed data saved successfully ✓")

        # Log file size
        file_size = Path(output_path).stat().st_size / 1024**2
        logger.info(f"File size: {file_size:.2f} MB")

    except Exception as e:
        logger.error(f"Error saving preprocessed data: {e}")
        raise


def preprocess_pipeline(df: pd.DataFrame, config_path: str = "src/config/config.yaml") -> pd.DataFrame:
    """
    Main preprocessing pipeline

    Args:
        df: Input DataFrame
        config_path: Path to configuration file

    Returns:
        Preprocessed DataFrame
    """
    # Load configuration
    config = load_config(config_path)

    # Preprocess questions
    df_processed = preprocess_questions(df, config)

    # Save processed data
    output_path = config['paths']['processed_data']
    save_processed_data(df_processed, output_path)

    return df_processed


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*60)
        logger.info("Starting Data Preprocessing Pipeline")
        logger.info("="*60)

        # Load configuration
        config = load_config()

        # Load ingested data (or ingest if not available)
        from src.data_pipeline.ingest import ingest_data
        df = ingest_data()

        logger.info(f"Loaded data shape: {df.shape}")

        # Run preprocessing pipeline
        df_processed = preprocess_pipeline(df)

        logger.info(f"Processed data shape: {df_processed.shape}")

        logger.info("="*60)
        logger.info("Data Preprocessing Pipeline Completed Successfully! ✓")
        logger.info("="*60)

        return df_processed

    except Exception as e:
        logger.error(f"Preprocessing pipeline failed: {e}")
        raise


if __name__ == "__main__":
    df = main()
    print(f"\nProcessed data shape: {df.shape}")
    print(f"\nSample preprocessed questions:")
    print(df[['question1', 'question2', 'is_duplicate']].head())
