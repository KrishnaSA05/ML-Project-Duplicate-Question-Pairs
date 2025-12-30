"""
Model Comparison Script
Run this after training to compare all models
"""
import json
import glob
from pathlib import Path
import pandas as pd

def compare_models():
    """Compare all trained models"""

    print("="*70)
    print("MODEL COMPARISON REPORT")
    print("="*70)

    # Find all metadata files
    metadata_files = glob.glob("src/models/saved_models/*_metadata.json")

    if not metadata_files:
        print("\n No trained models found!")
        print("Run training first: python src/training/train.py")
        return

    # Load all model results
    results = []
    for file_path in metadata_files:
        with open(file_path, 'r') as f:
            data = json.load(f)
            results.append({
                'Model': data['model_name'].upper(),
                'Accuracy': data['metrics']['accuracy'],
                'Precision': data['metrics']['precision'],
                'Recall': data['metrics']['recall'],
                'F1 Score': data['metrics']['f1'],
                'ROC-AUC': data['metrics']['roc_auc'],
                'Timestamp': data['timestamp']
            })

    # Create DataFrame
    df = pd.DataFrame(results)

    # Sort by accuracy
    df = df.sort_values('Accuracy', ascending=False)

    # Display results
    print("\n PERFORMANCE METRICS:\n")
    print(df.to_string(index=False))

    # Highlight best model
    print("\n" + "="*70)
    print("BEST MODEL")
    print("="*70)
    best_model = df.iloc[0]
    print(f"\nModel: {best_model['Model']}")
    print(f"Accuracy: {best_model['Accuracy']:.4f} ({best_model['Accuracy']*100:.2f}%)")
    print(f"F1 Score: {best_model['F1 Score']:.4f}")
    print(f"ROC-AUC: {best_model['ROC-AUC']:.4f}")

    # Performance comparison
    print("\n" + "="*70)
    print("IMPROVEMENT ANALYSIS")
    print("="*70)

    # Compare to baseline (Random Forest)
    baseline_acc = df[df['Model'] == 'RANDOM_FOREST']['Accuracy'].values
    if len(baseline_acc) > 0:
        baseline_acc = baseline_acc[0]
        print(f"\nBaseline (Random Forest): {baseline_acc:.4f}")

        for _, row in df.iterrows():
            if row['Model'] != 'RANDOM_FOREST':
                improvement = ((row['Accuracy'] - baseline_acc) / baseline_acc) * 100
                symbol = "📈" if improvement > 0 else "📉"
                print(f"{symbol} {row['Model']}: {improvement:+.2f}% vs baseline")

    # Ranking chart
    print("\n" + "="*70)
    print("MODEL RANKINGS")
    print("="*70)

    print("\nBy Accuracy:")
    for i, (_, row) in enumerate(df.iterrows(), 1):
        medal = ["🥇", "🥈", "🥉"][i-1] if i <= 3 else f"{i}."
        bar_length = int(row['Accuracy'] * 50)
        bar = "█" * bar_length
        print(f"{medal} {row['Model']:15} {bar} {row['Accuracy']:.4f}")

    # Export to CSV
    df.to_csv('model_comparison.csv', index=False)
    print("\nResults saved to: model_comparison.csv")

    print("\n" + "="*70)


if __name__ == "__main__":
    compare_models()
