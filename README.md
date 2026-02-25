# Quora Duplicate Question Detection - MLOps Project

[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.1-green.svg)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.7.1-orange.svg)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

A production-ready machine learning system for detecting duplicate question pairs from the Quora dataset. This project demonstrates a complete MLOps pipeline from data ingestion to model serving via REST API.

## 🎯 Project Overview

This system uses advanced NLP features and machine learning models (Random Forest & XGBoost) to identify whether two questions are duplicates. The project achieves **~79-82% accuracy** on the Quora Question Pairs dataset.

### Key Features

- ✅ **Complete Data Pipeline**: Automated data ingestion, preprocessing, and validation
- ✅ **Advanced Feature Engineering**: 6,021 features including BOW, fuzzy matching, and token features
- ✅ **Multiple ML Models**: Random Forest and XGBoost with hyperparameter tuning
- ✅ **MLflow Integration**: Full experiment tracking and model versioning
- ✅ **REST API**: Production-ready FastAPI service with interactive documentation
- ✅ **Docker Support**: Containerized training and serving
- ✅ **CI/CD Pipeline**: Automated testing and deployment with GitHub Actions

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Inference | Model Size |
|-------|----------|-----------|--------|----------|---------|-----------|------------|
| **SBERT** 🥇 | **80.98%** | 68.80% | **87.94%** | **77.20%** | **89.90%** | 100ms | 500MB |
| **CatBoost** ⚡ | 80.20% | **73.26%** | 72.33% | 72.79% | 88.43% | **40ms** | 50MB |
| **LightGBM** | 79.48% | 72.70% | 70.41% | 71.54% | 88.15% | 35ms | 48MB |
| **XGBoost** | 78.45% | 71.04% | 69.46% | 70.24% | 87.16% | 45ms | 52MB |
| **Random Forest** | 75.40% | 69.62% | 58.22% | 63.41% | 84.28% | 50ms | 45MB |

## **Key Insights**

✅ **SBERT** - Best for maximizing duplicate detection (highest recall: 87.94%)  
✅ **CatBoost** - Best for production deployment (2.5x faster, highest precision: 73.26%)  
✅ **Improvement** - 5.6 percentage point gain over baseline Random Forest  
✅ **ROC-AUC** - 89.9% shows excellent discrimination capability



## 🏗️ Project Structure

```
quora-question-pairs/
├── data/
│   ├── raw/                    # Raw data (train.csv)
│   ├── processed/              # Preprocessed data
│   ├── features/               # Engineered features
│   └── validation/             # Validation reports
│
├── src/
│   ├── config/
│   │   └── config.yaml         # Configuration file
│   │
│   ├── data_pipeline/
│   │   ├── ingest.py          # Data loading & sampling
│   │   ├── preprocess.py      # Text preprocessing
│   │   └── validate.py        # Data validation
│   │
│   ├── features/
│   │   └── build_features.py  # Feature engineering
│   │
│   ├── training/
│   │   ├── train.py           # Model training
│   │   ├── evaluate.py        # Model evaluation
│   │   └── tune.py            # Hyperparameter tuning
│   │
│   ├── models/
│   │   ├── model_registry.py  # Model versioning
│   │   └── saved_models/      # Trained models
│   │
│   ├── serving/
│   │   ├── app.py            # FastAPI application
│   │   └── schema.py         # API schemas
│   │
│   ├── monitoring/
│   │   ├── data_drift.py
│   │   ├── model_drift.py
│   │   └── performance.py
│   │
│   └── utils/
│       └── logger.py          # Logging utility
│
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   └── test_model.py
│
├── docker/
│   ├── Dockerfile.train       # Training container
│   └── Dockerfile.serve       # API container
│
├── .github/workflows/
│   └── ci-cd.yaml            # CI/CD pipeline
│
├── notebooks/
│   └── exploration.ipynb     # Exploratory analysis
│
├── docker-compose.yml        # Multi-container setup
├── requirements.txt          # Python dependencies
├── setup.py                  # Package setup
└── README.md                 # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker & Docker Compose (optional)
- 4GB RAM minimum
- Git

### Installation

1. **Clone the repository**
git clone https://github.com/KrishnaSA05/ML-Project-Duplicate-Question-Pairs.git
cd ML-Project-Duplicate-Question-Pairs
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup project structure**
```bash
python create_structure.py
```

5. **Add your data**
```bash
# Place train.csv in data/raw/
mv train.csv data/raw/
```

### Running the Pipeline

#### Option 1: Complete Pipeline (Recommended)

# 1. Data Pipeline
python run_data_pipeline.py

# 2. Feature Engineering
python src/features/build_features.py

# 3. Model Training
python src/training/train.py

# 4. Start API Server
uvicorn src.serving.app:app --reload
```

#### Option 2: Using Docker

# Build and run everything
docker-compose up

# Access API at http://localhost:8000
# Access MLflow at http://localhost:5000
```

## 📡 API Usage

### Interactive Documentation
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Single Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "question1": "What is the best way to learn Python?",
    "question2": "How can I learn Python programming effectively?"
  }'
```

**Response:**
```json
{
  "is_duplicate": 1,
  "confidence": 0.87,
  "question1_processed": "what is the best way to learn python",
  "question2_processed": "how can i learn python programming effectively"
}
```

### Batch Prediction

```python
import requests

payload = {
    "pairs": [
        {
            "question1": "What is Python?",
            "question2": "Can you explain Python programming?"
        },
        {
            "question1": "What is Java?",
            "question2": "How to cook rice?"
        }
    ]
}

response = requests.post('http://localhost:8000/predict/batch', json=payload)
print(response.json())
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Test API endpoints
python test_api.py
```

## 📊 MLflow Tracking

View experiment tracking:

```bash
mlflow ui
# Open http://localhost:5000
```

Features:
- Compare model runs
- Track hyperparameters
- Visualize metrics
- Model versioning

## 🔧 Configuration

All settings in `src/config/config.yaml`:

```yaml
data:
  sample_size: 30000
  random_state: 2
  test_size: 0.2

models:
  xgboost:
    n_estimators: 100
    max_depth: 7
    learning_rate: 0.1

api:
  host: "0.0.0.0"
  port: 8000
```

## 🎓 Feature Engineering

### 6,021 Total Features

1. **Basic Features (4)**: Length, word counts
2. **Word Features (2)**: Common words, total words
3. **Token Features (8)**: Stop words, first/last word match
4. **Length Features (3)**: Substring ratios
5. **Fuzzy Features (4)**: Similarity scores
6. **BOW Features (6,000)**: CountVectorizer (3,000 per question)

## 🐳 Docker Deployment

### Build Images

```bash
# Training image
docker build -f docker/Dockerfile.train -t quora-train .

# API image
docker build -f docker/Dockerfile.serve -t quora-api .
```

### Run Containers

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 🔄 CI/CD Pipeline

GitHub Actions automatically:
- ✅ Runs code quality checks (Black, Flake8, isort)
- ✅ Executes unit tests
- ✅ Builds Docker images
- ✅ Deploys to production (on main branch)

Trigger manual training:
- Go to Actions → ML Pipeline CI/CD → Run workflow

## 📈 Monitoring

### Data Drift Detection
```python
from src.monitoring.data_drift import detect_drift

drift_report = detect_drift(reference_data, current_data)
```

### Model Performance
```python
from src.monitoring.performance import track_performance

metrics = track_performance(model, new_data)
```

## 🔒 Production Considerations

### Security
- Add API key authentication
- Implement rate limiting
- Use HTTPS in production
- Restrict CORS origins

### Scalability
- Use multiple Uvicorn workers
- Deploy on Kubernetes
- Add load balancer
- Implement caching

### Monitoring
- Add Prometheus metrics
- Setup error tracking (Sentry)
- Log aggregation (ELK stack)
- Alert on model drift

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👨‍💻 Author

**Krishna Ambekar**
- GitHub: [KrishnaSA05](https://github.com/KrishnaSA05)
- LinkedIn: [Krishna Ambekar](www.linkedin.com/in/krishna-ambekar-b4a2641b2)
- Email: krishnaambekar07@gmail.com

## 🙏 Acknowledgments

- Quora for the dataset
- Kaggle community for inspiration
- FastAPI and MLflow teams for excellent tools

## 📚 Documentation

For detailed documentation, see:
- [Data Pipeline Guide](PHASE2_COMPLETE.md)
- [Feature Engineering Guide](PHASE3_COMPLETE.md)
- [Training Guide](PHASE4_COMPLETE.md)
- [API Guide](PHASE5_COMPLETE.md)
- [Docker Guide](PHASE6_COMPLETE.md)

## 🐛 Known Issues

- Training requires ~4GB RAM for 30k samples
- First API prediction may be slow (~2-3s) due to model loading
- BOW features can be memory intensive

## 🗺️ Roadmap

- [ ] Add more ML models (BERT, Neural Networks)
- [ ] Implement A/B testing framework
- [ ] Add real-time streaming predictions
- [ ] Build web UI for model interaction
- [ ] Add model explainability (SHAP, LIME)

## ⭐ Star History

If you find this project helpful, please consider giving it a star!

