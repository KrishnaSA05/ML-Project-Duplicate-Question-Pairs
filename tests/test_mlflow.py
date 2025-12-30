# test_mlflow.py
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

print("="*70)
print("TESTING MLFLOW SETUP")
print("="*70)

# Set tracking URI
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Test Experiment")

print("\n✓ MLflow configured")
print(f"  Tracking URI: file:./mlruns")

# Create dummy data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)

# Train with MLflow tracking
with mlflow.start_run(run_name="test_run") as run:
    print(f"\n✓ MLflow run started")
    print(f"  Run ID: {run.info.run_id}")
    
    # Log parameters
    mlflow.log_param("n_estimators", 10)
    mlflow.log_param("max_depth", 3)
    
    # Train model
    model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)
    
    # Log metrics
    accuracy = model.score(X, y)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("test_metric", 0.95)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    print(f"\n✓ Logged metrics:")
    print(f"  • accuracy: {accuracy:.4f}")
    print(f"\n✓ MLflow run completed successfully!")

print("\n" + "="*70)
print("✅ SUCCESS! MLflow is working!")
print("="*70)
print("\nNow you should see:")
print("  • mlruns/ directory created")
print("  • Test experiment logged")
print("\nNext steps:")
print("  1. Start MLflow UI: mlflow ui")
print("  2. Open: http://localhost:5000")
print("  3. You should see 'Test Experiment' with 1 run")
print("="*70)
