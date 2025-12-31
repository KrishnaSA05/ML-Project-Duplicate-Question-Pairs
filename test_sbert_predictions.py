"""
Test SBERT model predictions
Compare predictions with CatBoost and test on real examples
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent))

from src.models.sbert_model_vectorstore import SBERTVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)


def test_real_examples():
    """Test SBERT on real-world duplicate examples"""
    
    print("="*70)
    print("TESTING SBERT PREDICTIONS ON REAL EXAMPLES")
    print("="*70)
    
    # Load SBERT model
    print("\n⏳ Loading SBERT model from vector store...")
    try:
        detector = SBERTVectorStore.load_vectorstore('src/models/vectorstore')
        print(f"✓ Model loaded!")
        print(f"  Model: {detector.model_name}")
        print(f"  Threshold: {detector.threshold}")
        print(f"  Vectors in store: {detector.index.ntotal}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("\nTry running: python src/training/train_sbert.py")
        return
    
    # Test cases
    test_cases = [
        # Clear Duplicates (Should predict 1)
        {
            'q1': 'How do I learn Python programming?',
            'q2': 'What is the best way to learn Python?',
            'expected': 1,
            'label': 'Clear Duplicate'
        },
        {
            'q1': 'What is the capital of France?',
            'q2': 'What is the capital city of France?',
            'expected': 1,
            'label': 'Clear Duplicate'
        },
        {
            'q1': 'How can I lose weight fast?',
            'q2': 'What are the fastest ways to lose weight?',
            'expected': 1,
            'label': 'Clear Duplicate'
        },
        
        # Paraphrased Duplicates (Should predict 1)
        {
            'q1': 'How do I repair a flat tire on my bike?',
            'q2': 'Steps to fix a punctured bicycle wheel',
            'expected': 1,
            'label': 'Paraphrase Duplicate'
        },
        {
            'q1': 'What are good movies to watch?',
            'q2': 'Can you recommend some films?',
            'expected': 1,
            'label': 'Paraphrase Duplicate'
        },
        
        # Clear Non-Duplicates (Should predict 0)
        {
            'q1': 'How do I learn Python?',
            'q2': 'What is machine learning?',
            'expected': 0,
            'label': 'Clear Non-Duplicate'
        },
        {
            'q1': 'What is the capital of France?',
            'q2': 'What is the capital of Germany?',
            'expected': 0,
            'label': 'Clear Non-Duplicate'
        },
        {
            'q1': 'How do I cook pasta?',
            'q2': 'How do I play guitar?',
            'expected': 0,
            'label': 'Clear Non-Duplicate'
        },
        
        # Tricky Cases (Similar topic, different question)
        {
            'q1': 'How do I learn Python?',
            'q2': 'How long does it take to learn Python?',
            'expected': 0,
            'label': 'Tricky (Different Question)'
        },
        {
            'q1': 'What is Python used for?',
            'q2': 'How do I install Python?',
            'expected': 0,
            'label': 'Tricky (Same Topic)'
        },
        
        # Short Questions
        {
            'q1': 'Python tutorial?',
            'q2': 'Learn Python',
            'expected': 1,
            'label': 'Short Duplicate'
        },
        {
            'q1': 'Python?',
            'q2': 'Java?',
            'expected': 0,
            'label': 'Short Non-Duplicate'
        }
    ]
    
    # Test each case
    print("\n" + "="*70)
    print("TESTING PREDICTIONS")
    print("="*70)
    
    correct = 0
    total = len(test_cases)
    
    results = []
    
    for i, case in enumerate(test_cases, 1):
        q1 = case['q1']
        q2 = case['q2']
        expected = case['expected']
        label = case['label']
        
        # Get prediction
        prediction, similarity = detector.predict_pair(q1, q2)
        
        # Check if correct
        is_correct = (prediction == expected)
        if is_correct:
            correct += 1
        
        # Store result
        results.append({
            'case': i,
            'label': label,
            'q1': q1,
            'q2': q2,
            'expected': expected,
            'prediction': prediction,
            'similarity': similarity,
            'correct': is_correct
        })
        
        # Print result
        status = "✓" if is_correct else "✗"
        emoji = "🟢" if is_correct else "🔴"
        
        print(f"\n{emoji} Test Case {i}: {label}")
        print(f"   Q1: {q1}")
        print(f"   Q2: {q2}")
        print(f"   Expected: {expected} | Predicted: {prediction} | Similarity: {similarity:.4f}")
        print(f"   Result: {status} {'CORRECT' if is_correct else 'WRONG'}")
    
    # Summary
    accuracy = correct / total
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total Cases: {total}")
    print(f"Correct: {correct}")
    print(f"Wrong: {total - correct}")
    print(f"Accuracy: {accuracy*100:.2f}%")
    
    # Analyze by category
    print("\n" + "="*70)
    print("ANALYSIS BY CATEGORY")
    print("="*70)
    
    df_results = pd.DataFrame(results)
    
    for label in df_results['label'].unique():
        subset = df_results[df_results['label'] == label]
        acc = subset['correct'].mean()
        print(f"\n{label}:")
        print(f"  Accuracy: {acc*100:.2f}% ({subset['correct'].sum()}/{len(subset)})")
        print(f"  Avg Similarity: {subset['similarity'].mean():.4f}")
    
    # Show errors
    errors = df_results[df_results['correct'] == False]
    if len(errors) > 0:
        print("\n" + "="*70)
        print("ERRORS TO REVIEW")
        print("="*70)
        for _, row in errors.iterrows():
            print(f"\n❌ Case {row['case']}: {row['label']}")
            print(f"   Q1: {row['q1']}")
            print(f"   Q2: {row['q2']}")
            print(f"   Expected: {row['expected']} | Got: {row['prediction']} | Sim: {row['similarity']:.4f}")
            
            if row['prediction'] == 1 and row['expected'] == 0:
                print(f"   Issue: False Positive (predicted duplicate but not)")
            else:
                print(f"   Issue: False Negative (missed a duplicate)")
    
    return df_results


def test_similarity_search():
    """Test SBERT similarity search functionality"""
    
    print("\n\n" + "="*70)
    print("TESTING SIMILARITY SEARCH")
    print("="*70)
    
    # Load SBERT model
    print("\n⏳ Loading SBERT model...")
    detector = SBERTVectorStore.load_vectorstore('src/models/vectorstore')
    
    # Test queries
    test_queries = [
        "How do I learn Python programming?",
        "What is machine learning?",
        "How can I improve my resume?",
        "Best restaurants in New York",
        "How to fix a computer error?"
    ]
    
    print("\n" + "="*70)
    print("FINDING SIMILAR QUESTIONS")
    print("="*70)
    
    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        print(f"   Top 5 Similar Questions:")
        
        try:
            similar = detector.find_similar_questions(query, top_k=5)
            
            for i, (q, sim) in enumerate(similar, 1):
                print(f"   {i}. [{sim:.3f}] {q[:80]}...")
        
        except Exception as e:
            print(f"   ❌ Error: {e}")


def test_on_dataset():
    """Test SBERT on actual dataset"""
    
    print("\n\n" + "="*70)
    print("TESTING ON DATASET SAMPLE")
    print("="*70)
    
    # Load SBERT model
    print("\n⏳ Loading SBERT model...")
    detector = SBERTVectorStore.load_vectorstore('src/models/vectorstore')
    
    # Load test data
    print("⏳ Loading test data...")
    try:
        df = pd.read_csv('data/processed/processed_data.csv')
        
        # Take a small sample
        sample_size = 100
        df_sample = df.sample(n=sample_size, random_state=42)
        
        print(f"✓ Loaded {len(df_sample)} test pairs")
        
        # Make predictions
        print("\n⏳ Making predictions...")
        predictions, similarities = detector.predict(df_sample)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
        
        accuracy = accuracy_score(df_sample['is_duplicate'], predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            df_sample['is_duplicate'], 
            predictions, 
            average='binary'
        )
        
        cm = confusion_matrix(df_sample['is_duplicate'], predictions)
        
        print("\n" + "="*70)
        print("RESULTS ON DATASET SAMPLE")
        print("="*70)
        print(f"Sample Size: {sample_size}")
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        
        print(f"\n📊 Confusion Matrix:")
        print(f"                Predicted")
        print(f"              Not-Dup  Duplicate")
        print(f"Actual Not-Dup   {cm[0,0]:4d}     {cm[0,1]:4d}")
        print(f"       Duplicate {cm[1,0]:4d}     {cm[1,1]:4d}")
        
        # Show some predictions
        print("\n" + "="*70)
        print("SAMPLE PREDICTIONS")
        print("="*70)
        
        df_sample_copy = df_sample.copy()
        df_sample_copy['predicted'] = predictions
        df_sample_copy['similarity'] = similarities
        
        # Show correct predictions
        print("\n✅ CORRECT PREDICTIONS (Sample):")
        correct = df_sample_copy[df_sample_copy['is_duplicate'] == df_sample_copy['predicted']].head(3)
        for i, row in correct.iterrows():
            print(f"\n  Q1: {row['question1'][:60]}...")
            print(f"  Q2: {row['question2'][:60]}...")
            print(f"  Actual: {row['is_duplicate']} | Predicted: {row['predicted']} | Sim: {row['similarity']:.4f}")
        
        # Show errors
        errors = df_sample_copy[df_sample_copy['is_duplicate'] != df_sample_copy['predicted']]
        if len(errors) > 0:
            print("\n❌ ERRORS (Sample):")
            for i, row in errors.head(3).iterrows():
                print(f"\n  Q1: {row['question1'][:60]}...")
                print(f"  Q2: {row['question2'][:60]}...")
                print(f"  Actual: {row['is_duplicate']} | Predicted: {row['predicted']} | Sim: {row['similarity']:.4f}")
                
                if row['predicted'] == 1 and row['is_duplicate'] == 0:
                    print(f"  Issue: False Positive (thought it was duplicate)")
                else:
                    print(f"  Issue: False Negative (missed the duplicate)")
        
    except FileNotFoundError:
        print("❌ Dataset not found at data/processed/processed_data.csv")


def compare_with_catboost():
    """Compare SBERT predictions with CatBoost"""
    
    print("\n\n" + "="*70)
    print("COMPARING SBERT VS CATBOOST")
    print("="*70)
    
    # Load SBERT
    print("\n⏳ Loading SBERT model...")
    sbert = SBERTVectorStore.load_vectorstore('src/models/vectorstore')
    
    # Load CatBoost
    print("⏳ Loading CatBoost model...")
    try:
        import joblib
        from pathlib import Path
        
        # Find latest CatBoost model
        models_dir = Path("src/models/saved_models")
        catboost_files = list(models_dir.glob("catboost_*.pkl"))
        
        if not catboost_files:
            print("❌ CatBoost model not found")
            return
        
        latest_catboost = sorted(catboost_files)[-1]
        catboost = joblib.load(latest_catboost)
        print(f"✓ Loaded: {latest_catboost.name}")
        
        # Test cases
        test_cases = [
            ('How do I learn Python?', 'What is the best way to learn Python?', 1),
            ('How do I learn Python?', 'What is machine learning?', 0),
            ('What is the capital of France?', 'What is the capital of Germany?', 0),
        ]
        
        print("\n" + "="*70)
        print("MODEL COMPARISON ON TEST CASES")
        print("="*70)
        
        for q1, q2, expected in test_cases:
            # SBERT prediction
            sbert_pred, sbert_sim = sbert.predict_pair(q1, q2)
            
            # CatBoost prediction (would need features)
            print(f"\nQ1: {q1}")
            print(f"Q2: {q2}")
            print(f"Expected: {expected}")
            print(f"SBERT:    {sbert_pred} (similarity: {sbert_sim:.4f})")
            print(f"CatBoost: [Need feature engineering to compare]")
            
            status = "✓" if sbert_pred == expected else "✗"
            print(f"SBERT Result: {status}")
    
    except Exception as e:
        print(f"❌ Error: {e}")


def main():
    """Run all tests"""
    
    print("="*70)
    print("SBERT MODEL TESTING SUITE")
    print("="*70)
    
    # Test 1: Real examples
    print("\n📝 Test 1: Real-world examples")
    test_real_examples()
    
    # Test 2: Similarity search
    print("\n\n🔍 Test 2: Similarity search")
    test_similarity_search()
    
    # Test 3: Dataset sample
    print("\n\n📊 Test 3: Dataset sample")
    test_on_dataset()
    
    # Test 4: Compare with CatBoost
    print("\n\n⚖️  Test 4: Compare with CatBoost")
    compare_with_catboost()
    
    print("\n\n" + "="*70)
    print("✅ ALL TESTS COMPLETED!")
    print("="*70)


if __name__ == "__main__":
    main()
