"""
FastAPI Application for Quora Duplicate Question Detection
Serves trained model via REST API
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import joblib
import yaml
from pathlib import Path
import sys
from typing import List
import uvicorn

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.serving.schema import (
    QuestionPair, BatchQuestionPairs,
    PredictionResponse, BatchPredictionResponse,
    HealthResponse, ErrorResponse
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Quora Duplicate Question Detection API",
    description="ML API for detecting duplicate question pairs",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and vectorizer
model = None
vectorizer = None
config = None


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def preprocess_question(q: str) -> str:
    """
    Preprocess question text (same as training preprocessing)

    Args:
        q: Question string

    Returns:
        Preprocessed question string
    """
    import re
    from bs4 import BeautifulSoup

    if pd.isna(q) or not isinstance(q, str):
        return ""

    # Convert to lowercase
    q = str(q).lower().strip()

    # Remove HTML tags
    q = BeautifulSoup(q, 'lxml').get_text()

    # Remove punctuation and special characters
    q = re.sub(r'[^a-zA-Z0-9\s]', '', q)

    # Remove extra whitespaces
    q = re.sub(r'\s+', ' ', q).strip()

    return q


def extract_features_from_pair(q1: str, q2: str) -> pd.DataFrame:
    """
    Extract all features from a question pair

    Args:
        q1: Preprocessed question 1
        q2: Preprocessed question 2

    Returns:
        DataFrame with features
    """
    from nltk.corpus import stopwords
    from fuzzywuzzy import fuzz
    import distance

    # Create a row as dict
    row = {'question1': q1, 'question2': q2}
    df_row = pd.DataFrame([row])

    # Import feature extraction functions
    from src.features.build_features import (
        extract_basic_features,
        extract_word_features,
        extract_token_features,
        extract_length_features,
        extract_fuzzy_features
    )

    # Extract all features
    df_features = extract_basic_features(df_row)
    df_features = extract_word_features(df_features)
    df_features = extract_token_features(df_features)
    df_features = extract_length_features(df_features)
    df_features = extract_fuzzy_features(df_features)

    # Extract BOW features using loaded vectorizer
    questions = [q1, q2]
    q_bow = vectorizer.transform(questions).toarray()
    q1_bow, q2_bow = q_bow[0], q_bow[1]

    # Create BOW DataFrame
    temp_df1 = pd.DataFrame([q1_bow])
    temp_df2 = pd.DataFrame([q2_bow])
    bow_df = pd.concat([temp_df1, temp_df2], axis=1)

    # Drop non-feature columns
    final_features = df_features.drop(columns=['question1', 'question2'])

    # Concatenate with BOW features
    final_features = pd.concat([final_features, bow_df], axis=1)

    return final_features


@app.on_event("startup")
async def startup_event():
    """Load model and vectorizer on startup"""
    global model, vectorizer, config

    try:
        logger.info("="*60)
        logger.info("Starting FastAPI Application")
        logger.info("="*60)

        # Load configuration
        config = load_config()
        logger.info("Configuration loaded ✓")

        # Load model
        model_path = config['api']['model_path']
        logger.info(f"Loading model from {model_path}...")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully ✓")

        # Load vectorizer
        vectorizer_path = config['api']['vectorizer_path']
        logger.info(f"Loading vectorizer from {vectorizer_path}...")
        vectorizer = joblib.load(vectorizer_path)
        logger.info("Vectorizer loaded successfully ✓")

        # Download NLTK stopwords if needed
        try:
            from nltk.corpus import stopwords
            stopwords.words('english')
        except LookupError:
            import nltk
            nltk.download('stopwords', quiet=True)

        logger.info("="*60)
        logger.info("API Ready to serve predictions! 🚀")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Failed to start API: {e}")
        raise


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Quora Duplicate Question Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint
    Returns API status and model information
    """
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_path=config['api']['model_path'] if config else None,
        vectorizer_loaded=vectorizer is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(question_pair: QuestionPair):
    """
    Predict if two questions are duplicates

    Args:
        question_pair: QuestionPair object with question1 and question2

    Returns:
        PredictionResponse with prediction and confidence
    """
    try:
        if model is None or vectorizer is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model or vectorizer not loaded"
            )

        logger.info(f"Received prediction request")

        # Preprocess questions
        q1_processed = preprocess_question(question_pair.question1)
        q2_processed = preprocess_question(question_pair.question2)

        if not q1_processed or not q2_processed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Questions cannot be empty after preprocessing"
            )

        # Extract features
        features = extract_features_from_pair(q1_processed, q2_processed)

        # Make prediction
        prediction = model.predict(features)[0]
        confidence = model.predict_proba(features)[0][prediction]

        logger.info(f"Prediction: {prediction}, Confidence: {confidence:.4f}")

        return PredictionResponse(
            is_duplicate=int(prediction),
            confidence=float(confidence),
            question1_processed=q1_processed,
            question2_processed=q2_processed
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(batch: BatchQuestionPairs):
    """
    Predict for multiple question pairs (batch prediction)

    Args:
        batch: BatchQuestionPairs object with list of question pairs

    Returns:
        BatchPredictionResponse with list of predictions
    """
    try:
        if model is None or vectorizer is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model or vectorizer not loaded"
            )

        logger.info(f"Received batch prediction request with {len(batch.pairs)} pairs")

        predictions = []

        for pair in batch.pairs:
            # Preprocess questions
            q1_processed = preprocess_question(pair.question1)
            q2_processed = preprocess_question(pair.question2)

            if not q1_processed or not q2_processed:
                # Skip empty pairs
                logger.warning("Skipping empty question pair")
                continue

            # Extract features
            features = extract_features_from_pair(q1_processed, q2_processed)

            # Make prediction
            prediction = model.predict(features)[0]
            confidence = model.predict_proba(features)[0][prediction]

            predictions.append(PredictionResponse(
                is_duplicate=int(prediction),
                confidence=float(confidence),
                question1_processed=q1_processed,
                question2_processed=q2_processed
            ))

        logger.info(f"Batch prediction completed: {len(predictions)} predictions")

        return BatchPredictionResponse(
            predictions=predictions,
            total_processed=len(predictions)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "detail": str(exc)}
    )


def main():
    """Run the FastAPI application"""
    config = load_config()
    api_config = config['api']

    uvicorn.run(
        "src.serving.app:app",
        host=api_config['host'],
        port=api_config['port'],
        reload=api_config['reload']
    )


if __name__ == "__main__":
    main()
