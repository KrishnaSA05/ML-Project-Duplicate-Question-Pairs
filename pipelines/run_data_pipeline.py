"""
Complete Data Pipeline Runner
Orchestrates the entire data pipeline: ingest -> preprocess -> validate
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.data_pipeline.ingest import ingest_data
from src.data_pipeline.preprocess import preprocess_pipeline
from src.data_pipeline.validate import validate_data, save_validation_report
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_data_pipeline(config_path: str = "src/config/config.yaml"):
    """
    Run the complete data pipeline

    Args:
        config_path: Path to configuration file
    """
    try:
        logger.info("="*70)
        logger.info("STARTING COMPLETE DATA PIPELINE")
        logger.info("="*70)

        # Step 1: Data Ingestion
        logger.info("\n" + "="*70)
        logger.info("STEP 1: DATA INGESTION")
        logger.info("="*70)
        df_raw = ingest_data(config_path)
        logger.info(f"✓ Ingestion completed. Shape: {df_raw.shape}")

        # Step 2: Data Preprocessing
        logger.info("\n" + "="*70)
        logger.info("STEP 2: DATA PREPROCESSING")
        logger.info("="*70)
        df_processed = preprocess_pipeline(df_raw, config_path)
        logger.info(f"✓ Preprocessing completed. Shape: {df_processed.shape}")

        # Step 3: Data Validation
        logger.info("\n" + "="*70)
        logger.info("STEP 3: DATA VALIDATION")
        logger.info("="*70)
        validation_results = validate_data(df_processed)
        save_validation_report(validation_results)
        logger.info("✓ Validation completed")

        # Final Summary
        logger.info("\n" + "="*70)
        logger.info("PIPELINE SUMMARY")
        logger.info("="*70)
        logger.info(f"Total records processed: {len(df_processed)}")
        logger.info(f"Final dataset saved to: data/processed/processed_data.csv")
        logger.info(f"Validation report saved to: data/validation/validation_report.txt")

        logger.info("\n" + "="*70)
        logger.info("✅ COMPLETE DATA PIPELINE FINISHED SUCCESSFULLY!")
        logger.info("="*70)

        return df_processed

    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    df = run_data_pipeline()
    print(f"\n✅ Pipeline completed! Processed {len(df)} records.")
    print(f"\nSample of processed data:")
    print(df[['question1', 'question2', 'is_duplicate']].head(3))
