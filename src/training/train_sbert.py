"""
Training script for Pure SBERT model with Vector Store
Uses FAISS for efficient similarity search and embedding storage
"""
import sys
from pathlib import Path
import json
import numpy as np
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.sbert_model_vectorstore import SBERTVectorStore, train_sbert_with_vectorstore
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_sbert_metadata(detector, metrics):
    """
    Save SBERT metadata to saved_models directory
    """
    from pathlib import Path
    import json
    from datetime import datetime
    
    # Create metadata
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    metadata = {
        'model_name': 'Pure SBERT',
        'model_type': 'sbert',
        'sbert_model': detector.model_name,
        'threshold': float(detector.threshold),
        'embedding_dim': int(detector.embedding_dim),
        'timestamp': timestamp,
        'metrics': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1': float(metrics['f1']),
            'roc_auc': float(metrics['roc_auc'])
        }
    }
    
    # Save to saved_models directory (for comparison script)
    save_path = Path("src/models/saved_models")
    save_path.mkdir(parents=True, exist_ok=True)
    
    metadata_file = save_path / f"sbert_model_{timestamp}_metadata.json"
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"\n✓ Metadata saved to {metadata_file}")
    
    return metadata_file


def main():
    """Main training function with vector store"""
    try:
        logger.info("="*70)
        logger.info("STARTING PURE SBERT TRAINING WITH VECTOR STORE")
        logger.info("="*70)
        
        # Train model and build vector store
        detector, metrics = train_sbert_with_vectorstore()
        
        logger.info("\n" + "="*70)
        logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*70)
        
        logger.info("\n📊 Final Results:")
        logger.info(f"  Model: Pure SBERT with Vector Store ({detector.model_name})")
        logger.info(f"  Threshold: {detector.threshold:.2f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # ⭐ SAVE METADATA FOR COMPARISON (THIS WAS MISSING!)
        logger.info("\n" + "="*70)
        logger.info("💾 SAVING METADATA FOR MODEL COMPARISON")
        logger.info("="*70)
        save_sbert_metadata(detector, metrics)
        
        # Test similarity search
        logger.info("\n" + "="*70)
        logger.info("🔍 TESTING SIMILARITY SEARCH")
        logger.info("="*70)
        
        test_questions = [
            "How do I learn Python?",
            "What is machine learning?",
            "How can I improve my programming skills?"
        ]
        
        for test_q in test_questions:
            logger.info(f"\nQuery: '{test_q}'")
            try:
                similar = detector.find_similar_questions(test_q, top_k=3)
                logger.info("Top 3 similar questions:")
                for i, (q, sim) in enumerate(similar, 1):
                    logger.info(f"  {i}. [{sim:.3f}] {q[:80]}...")
            except Exception as e:
                logger.warning(f"  ⚠️  Similarity search failed: {e}")
        
        # Show vector store stats
        logger.info("\n" + "="*70)
        logger.info("📦 VECTOR STORE STATISTICS")
        logger.info("="*70)
        logger.info(f"  Total vectors: {detector.index.ntotal}")
        logger.info(f"  Embedding dimension: {detector.embedding_dim}")
        logger.info(f"  Cached embeddings: {len(detector.embedding_cache)}")
        logger.info(f"  Storage location: src/models/vectorstore/")
        
        logger.info("\n" + "="*70)
        logger.info("🚀 NEXT STEPS")
        logger.info("="*70)
        logger.info("\n1. Compare with traditional models:")
        logger.info("   python compare_models.py")
        logger.info("\n2. Test predictions:")
        logger.info("   python test_sbert_predictions.py")
        logger.info("\n3. Start API with SBERT:")
        logger.info("   python main_cli.py serve")
        logger.info("\n4. Test similarity search:")
        logger.info("   python test_similarity_search.py")
        logger.info("\n5. Load model later (fast!):")
        logger.info("   from src.models.sbert_model_vectorstore import SBERTVectorStore")
        logger.info("   detector = SBERTVectorStore.load_vectorstore()")
        
        logger.info("\n" + "="*70)
        logger.info("✅ ALL DONE! SBERT MODEL READY TO USE!")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
