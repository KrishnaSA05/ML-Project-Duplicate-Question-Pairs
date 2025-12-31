"""
Compare all models - Traditional ML vs Pure SBERT
"""
import pandas as pd
import json
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

print("="*70)
print("MODEL COMPARISON: Traditional ML vs Pure SBERT")
print("="*70)

models_dir = Path("src/models/saved_models")
results = []

# Check if directory exists
if not models_dir.exists():
    print(f"\n❌ Error: Directory not found: {models_dir}")
    print("Make sure you've trained models first!")
    sys.exit(1)

# Load all model metadata
metadata_files = list(models_dir.glob("*_metadata.json"))

if not metadata_files:
    print(f"\n❌ No model metadata files found in {models_dir}")
    print("\nMake sure you have trained models:")
    print("  • python src/training/train.py")
    print("  • python src/training/train_sbert.py")
    sys.exit(1)

print(f"\nFound {len(metadata_files)} metadata files:")

for metadata_file in metadata_files:
    print(f"  • {metadata_file.name}")
    
    try:
        with open(metadata_file, 'r') as f:
            data = json.load(f)
        
        # Check if it has required fields
        if 'metrics' in data and 'timestamp' in data:
            model_name = data.get('model_name', metadata_file.stem.replace('_metadata', ''))
            
            results.append({
                'Model': model_name,
                'Type': data.get('model_type', 'traditional'),
                'Accuracy': data['metrics'].get('accuracy', 0.0),
                'Precision': data['metrics'].get('precision', 0.0),
                'Recall': data['metrics'].get('recall', 0.0),
                'F1 Score': data['metrics'].get('f1', 0.0),
                'ROC-AUC': data['metrics'].get('roc_auc', 0.0),
                'Timestamp': data['timestamp']
            })
            print(f"    ✓ Loaded: {model_name}")
        else:
            print(f"    ⚠️  Skipped: Missing required fields")
    
    except Exception as e:
        print(f"    ✗ Error loading {metadata_file.name}: {e}")

# Check if we have any results
if not results:
    print("\n❌ No valid model results found!")
    print("\nPlease train models first:")
    print("  1. python src/training/train.py         # Traditional ML models")
    print("  2. python src/training/train_sbert.py   # Pure SBERT model")
    sys.exit(1)

# Create DataFrame and sort
df_results = pd.DataFrame(results)
df_results = df_results.sort_values('Accuracy', ascending=False)

# Display all models
print("\n" + "="*70)
print("📊 ALL MODELS RANKED BY ACCURACY")
print("="*70)
print(df_results.to_string(index=False))

# Best model
best_model = df_results.iloc[0]
print("\n" + "="*70)
print(f"🏆 BEST MODEL: {best_model['Model']}")
print("="*70)
print(f"   Accuracy:  {best_model['Accuracy']:.4f} ({best_model['Accuracy']*100:.2f}%)")
print(f"   Precision: {best_model['Precision']:.4f}")
print(f"   Recall:    {best_model['Recall']:.4f}")
print(f"   F1 Score:  {best_model['F1 Score']:.4f}")
print(f"   ROC-AUC:   {best_model['ROC-AUC']:.4f}")
print(f"   Type:      {best_model['Type']}")
print(f"   Timestamp: {best_model['Timestamp']}")

# Compare by type (if multiple types exist)
if len(df_results['Type'].unique()) > 1:
    print("\n" + "="*70)
    print("📈 COMPARISON BY TYPE")
    print("="*70)
    type_comparison = df_results.groupby('Type')[['Accuracy', 'F1 Score', 'ROC-AUC']].mean()
    print(type_comparison)
    
    # Show which type is better
    best_type = type_comparison['Accuracy'].idxmax()
    improvement = (type_comparison.loc[best_type, 'Accuracy'] - 
                   type_comparison['Accuracy'].min()) * 100
    
    print(f"\n💡 Insight:")
    print(f"   {best_type.upper()} models perform {improvement:.2f}% better on average")

# Show improvement over baseline
baseline_acc = df_results['Accuracy'].min()
best_acc = df_results['Accuracy'].max()
improvement = (best_acc - baseline_acc) * 100

print("\n" + "="*70)
print("📈 IMPROVEMENT ANALYSIS")
print("="*70)
print(f"   Baseline (worst):  {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
print(f"   Best model:        {best_acc:.4f} ({best_acc*100:.2f}%)")
print(f"   Improvement:       +{improvement:.2f} percentage points")

# Detailed comparison table
print("\n" + "="*70)
print("📋 DETAILED METRICS COMPARISON")
print("="*70)

# Format for better readability
df_display = df_results[['Model', 'Type', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']].copy()
for col in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']:
    df_display[col] = df_display[col].apply(lambda x: f"{x:.4f}")

print(df_display.to_string(index=False))

# Save to CSV
output_file = "model_comparison_results.csv"
df_results.to_csv(output_file, index=False)
print(f"\n✓ Results saved to: {output_file}")

print("\n" + "="*70)
print("🎯 RECOMMENDATIONS")
print("="*70)

# Give recommendations based on results
if best_model['Type'] == 'sbert':
    print("\n✅ Pure SBERT model performs best!")
    print("   Recommended for production deployment.")
    print("   Benefits:")
    print("   • Better semantic understanding")
    print("   • No feature engineering needed")
    print("   • Robust to paraphrases")
else:
    print(f"\n✅ {best_model['Model']} performs best!")
    print("   Consider trying Pure SBERT for potential improvement:")
    print("   python src/training/train_sbert.py")

print("\n" + "="*70)
