"""
API Schema Module
Defines request and response models using Pydantic
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional


class QuestionPair(BaseModel):
    """Request model for a single question pair"""
    question1: str = Field(..., description="First question text", min_length=1)
    question2: str = Field(..., description="Second question text", min_length=1)

    @validator('question1', 'question2')
    def validate_question(cls, v):
        """Validate that question is not empty or just whitespace"""
        if not v or not v.strip():
            raise ValueError("Question cannot be empty")
        return v.strip()

    class Config:
        json_schema_extra = {
            "example": {
                "question1": "What is the best way to learn Python?",
                "question2": "How can I learn Python programming effectively?"
            }
        }


class BatchQuestionPairs(BaseModel):
    """Request model for batch predictions"""
    pairs: List[QuestionPair] = Field(..., description="List of question pairs", min_items=1, max_items=100)

    class Config:
        json_schema_extra = {
            "example": {
                "pairs": [
                    {
                        "question1": "What is the best way to learn Python?",
                        "question2": "How can I learn Python programming effectively?"
                    },
                    {
                        "question1": "What is machine learning?",
                        "question2": "Can you explain artificial intelligence?"
                    }
                ]
            }
        }


class PredictionResponse(BaseModel):
    """Response model for single prediction"""
    is_duplicate: int = Field(..., description="Prediction: 1 for duplicate, 0 for not duplicate")
    confidence: float = Field(..., description="Prediction confidence (probability)", ge=0.0, le=1.0)
    question1_processed: str = Field(..., description="Preprocessed question 1")
    question2_processed: str = Field(..., description="Preprocessed question 2")

    class Config:
        json_schema_extra = {
            "example": {
                "is_duplicate": 1,
                "confidence": 0.87,
                "question1_processed": "what is the best way to learn python",
                "question2_processed": "how can i learn python programming effectively"
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_processed: int = Field(..., description="Total number of pairs processed")

    class Config:
        json_schema_extra = {
            "example": {
                "predictions": [
                    {
                        "is_duplicate": 1,
                        "confidence": 0.87,
                        "question1_processed": "what is the best way to learn python",
                        "question2_processed": "how can i learn python programming effectively"
                    },
                    {
                        "is_duplicate": 0,
                        "confidence": 0.23,
                        "question1_processed": "what is machine learning",
                        "question2_processed": "can you explain artificial intelligence"
                    }
                ],
                "total_processed": 2
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_path: Optional[str] = Field(None, description="Path to loaded model")
    vectorizer_loaded: bool = Field(..., description="Whether vectorizer is loaded")
    version: str = Field(..., description="API version")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "model_path": "src/models/saved_models/best_model.pkl",
                "vectorizer_loaded": True,
                "version": "1.0.0"
            }
        }


class ErrorResponse(BaseModel):
    """Response model for errors"""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Prediction failed",
                "detail": "Invalid input format"
            }
        }
