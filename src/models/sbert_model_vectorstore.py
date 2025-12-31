"""
Pure SBERT with FAISS Vector Store
Enhanced version with persistent embeddings and fast similarity search
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from pathlib import Path
from tqdm import tqdm
import torch

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SBERTVectorStore:
    """
    SBERT model with FAISS vector store for efficient similarity search
    """
    
    def __init__(self, model_name='all-mpnet-base-v2', threshold=0.75):
        """Initialize SBERT with vector store"""
        logger.info("="*70)
        logger.info("INITIALIZING SBERT WITH VECTOR STORE")
        logger.info("="*70)
        
        # Load SBERT model
        logger.info(f"\n⏳ Loading SBERT model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.threshold = threshold
        
        # GPU support
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = self.model.to(self.device)
        
        # Get embedding dimension
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"✓ Model loaded")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Embedding dim: {self.embedding_dim}")
        
        # Initialize FAISS index
        self.index = None
        self.question_map = {}  # Maps index ID to question text
        self.embedding_cache = {}  # Maps question to embedding
        
        logger.info("✓ Vector store initialized")
    
    
    def build_index(self, questions, batch_size=32):
        """
        Build FAISS index from questions
        
        Args:
            questions: List of unique question strings
            batch_size: Batch size for encoding
        """
        logger.info("="*70)
        logger.info("BUILDING VECTOR STORE INDEX")
        logger.info("="*70)
        
        logger.info(f"\n1. Encoding {len(questions)} questions...")
        
        # Encode all questions
        embeddings = self.model.encode(
            questions,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            device=self.device
        )
        
        logger.info(f"✓ Embeddings created: {embeddings.shape}")
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index
        logger.info("\n2. Building FAISS index...")
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product (cosine for normalized)
        self.index.add(embeddings)
        
        logger.info(f"✓ FAISS index built")
        logger.info(f"  Index size: {self.index.ntotal} vectors")
        logger.info(f"  Dimension: {self.embedding_dim}")
        
        # Build question mapping
        logger.info("\n3. Building question mapping...")
        self.question_map = {i: q for i, q in enumerate(questions)}
        self.embedding_cache = {q: emb for q, emb in zip(questions, embeddings)}
        
        logger.info(f"✓ Mapping created: {len(self.question_map)} entries")
        logger.info("\n" + "="*70)
        logger.info("✅ VECTOR STORE READY!")
        logger.info("="*70)
    
    
    def get_embedding(self, question):
        """
        Get embedding for a question (with caching)
        
        Args:
            question: Question string
            
        Returns:
            Normalized embedding vector
        """
        if question in self.embedding_cache:
            return self.embedding_cache[question]
        
        # Encode new question
        embedding = self.model.encode(question, convert_to_numpy=True)
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        # Cache it
        self.embedding_cache[question] = embedding
        
        return embedding
    
    
    def compute_similarity(self, q1, q2):
        """
        Compute similarity between two questions
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Cosine similarity (0-1)
        """
        emb1 = self.get_embedding(q1)
        emb2 = self.get_embedding(q2)
        
        # Cosine similarity (dot product of normalized vectors)
        similarity = np.dot(emb1, emb2)
        
        return float(similarity)
    
    
    def find_similar_questions(self, question, top_k=5):
        """
        Find most similar questions in the vector store
        
        Args:
            question: Query question
            top_k: Number of similar questions to return
            
        Returns:
            List of (question, similarity_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Get embedding
        embedding = self.get_embedding(question)
        embedding = embedding.reshape(1, -1)  # Shape: (1, embedding_dim)
        
        # Search in FAISS
        similarities, indices = self.index.search(embedding, top_k)
        
        # Build results
        results = []
        for idx, sim in zip(indices[0], similarities[0]):
            if idx < len(self.question_map):
                results.append((self.question_map[idx], float(sim)))
        
        return results
    
    
    def predict_pair(self, q1, q2):
        """
        Predict if question pair is duplicate
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            prediction (0 or 1), similarity_score
        """
        similarity = self.compute_similarity(q1, q2)
        prediction = 1 if similarity >= self.threshold else 0
        
        return prediction, similarity
    
    
    def predict(self, df):
        """
        Predict duplicates for DataFrame of question pairs
        
        Args:
            df: DataFrame with 'question1' and 'question2' columns
            
        Returns:
            predictions, similarities
        """
        logger.info(f"Making predictions for {len(df)} pairs...")
        
        similarities = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing similarities"):
            sim = self.compute_similarity(row['question1'], row['question2'])
            similarities.append(sim)
        
        similarities = np.array(similarities)
        predictions = (similarities >= self.threshold).astype(int)
        
        logger.info(f"✓ Predictions complete")
        
        return predictions, similarities
    
    
    def save_vectorstore(self, save_dir='src/models/vectorstore'):
        """
        Save FAISS index and mappings to disk
        
        Args:
            save_dir: Directory to save files
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving vector store to {save_dir}...")
        
        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, str(save_dir / "faiss_index.bin"))
            logger.info("  ✓ FAISS index saved")
        
        # Save question mapping
        with open(save_dir / "question_map.pkl", 'wb') as f:
            pickle.dump(self.question_map, f)
        logger.info("  ✓ Question mapping saved")
        
        # Save embedding cache
        with open(save_dir / "embedding_cache.pkl", 'wb') as f:
            pickle.dump(self.embedding_cache, f)
        logger.info("  ✓ Embedding cache saved")
        
        # Save metadata
        metadata = {
            'model_name': self.model_name,
            'threshold': self.threshold,
            'embedding_dim': self.embedding_dim,
            'num_questions': len(self.question_map)
        }
        with open(save_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        logger.info("  ✓ Metadata saved")
        
        logger.info(f"✓ Vector store saved successfully!")
    
    
    @classmethod
    def load_vectorstore(cls, load_dir='src/models/vectorstore'):
        """
        Load FAISS index and mappings from disk
        
        Args:
            load_dir: Directory to load from
            
        Returns:
            Loaded SBERTVectorStore instance
        """
        load_dir = Path(load_dir)
        
        logger.info(f"Loading vector store from {load_dir}...")
        
        # Load metadata
        with open(load_dir / "metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        # Create instance
        instance = cls(
            model_name=metadata['model_name'],
            threshold=metadata['threshold']
        )
        
        # Load FAISS index
        if (load_dir / "faiss_index.bin").exists():
            instance.index = faiss.read_index(str(load_dir / "faiss_index.bin"))
            logger.info(f"  ✓ FAISS index loaded ({instance.index.ntotal} vectors)")
        
        # Load question mapping
        with open(load_dir / "question_map.pkl", 'rb') as f:
            instance.question_map = pickle.load(f)
        logger.info(f"  ✓ Question mapping loaded ({len(instance.question_map)} entries)")
        
        # Load embedding cache
        with open(load_dir / "embedding_cache.pkl", 'rb') as f:
            instance.embedding_cache = pickle.load(f)
        logger.info(f"  ✓ Embedding cache loaded ({len(instance.embedding_cache)} entries)")
        
        logger.info("✓ Vector store loaded successfully!")
        
        return instance


def train_sbert_with_vectorstore(config_path='src/config/config.yaml'):
    """
    Train SBERT model and build vector store
    """
    import yaml
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    import json
    from datetime import datetime
    
    logger.info("="*70)
    logger.info("TRAINING SBERT WITH VECTOR STORE")
    logger.info("="*70)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data
    processed_path = config['paths']['processed_data']
    logger.info(f"\nLoading data from {processed_path}")
    df = pd.read_csv(processed_path)
    logger.info(f"✓ Data loaded: {df.shape}")
    
    # Get unique questions
    logger.info("\nExtracting unique questions...")
    all_questions = pd.concat([df['question1'], df['question2']]).unique()
    logger.info(f"✓ Found {len(all_questions)} unique questions")
    
    # Initialize model
    detector = SBERTVectorStore(
        model_name='all-mpnet-base-v2',
        threshold=0.75
    )
    
    # Build vector store
    detector.build_index(all_questions, batch_size=32)
    
    # Save vector store
    detector.save_vectorstore('src/models/vectorstore')
    
    # Split data and evaluate
    X = df[['question1', 'question2']]
    y = df[config['training']['target_column']]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state'],
        stratify=y
    )
    
    # Find optimal threshold
    logger.info("\nFinding optimal threshold...")
    X_val, _, y_val, _ = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    best_threshold = 0.75
    best_f1 = 0.0
    
    for threshold in np.arange(0.60, 0.86, 0.05):
        detector.threshold = threshold
        preds, _ = detector.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(y_val, preds, average='binary')
        
        logger.info(f"  Threshold {threshold:.2f}: F1 = {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    detector.threshold = best_threshold
    logger.info(f"\n✓ Optimal threshold: {best_threshold:.2f}")
    
    # Evaluate on test set
    logger.info("\nEvaluating on test set...")
    predictions, similarities = detector.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average='binary')
    roc_auc = roc_auc_score(y_test, similarities)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
    
    logger.info(f"\n📊 Results:")
    logger.info(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # ⭐ SAVE METADATA TO saved_models DIRECTORY (FOR COMPARISON)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    metadata = {
        'model_name': 'Pure SBERT',
        'model_type': 'sbert',
        'sbert_model': detector.model_name,
        'threshold': float(detector.threshold),
        'embedding_dim': int(detector.embedding_dim),
        'timestamp': timestamp,
        'metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'roc_auc': float(roc_auc)
        }
    }
    
    # Save to saved_models directory (for comparison script)
    save_path = Path("src/models/saved_models")
    save_path.mkdir(parents=True, exist_ok=True)
    
    metadata_file = save_path / f"sbert_model_{timestamp}_metadata.json"
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"\n✓ Metadata also saved to {metadata_file} for comparison")
    
    return detector, metrics


if __name__ == "__main__":
    detector, metrics = train_sbert_with_vectorstore()
    
    # Test similarity search
    test_question = "How do I learn Python?"
    print(f"\n\n{'='*70}")
    print(f"TESTING SIMILARITY SEARCH")
    print(f"{'='*70}")
    print(f"\nQuery: {test_question}")
    print(f"\nTop 5 Similar Questions:")
    
    similar = detector.find_similar_questions(test_question, top_k=5)
    for i, (q, sim) in enumerate(similar, 1):
        print(f"{i}. [{sim:.3f}] {q}")
