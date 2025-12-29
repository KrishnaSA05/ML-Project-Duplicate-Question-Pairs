"""
Feature Engineering Module
Extracts all features from question pairs including:
- Basic features (length, word counts)
- Token features (common words, stop words)
- Length features (longest substring)
- Fuzzy features (similarity scores)
- BOW features (CountVectorizer)
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import sys
from fuzzywuzzy import fuzz
import distance
from sklearn.feature_extraction.text import CountVectorizer
import joblib
from nltk.corpus import stopwords
import nltk

# Download stopwords if not available
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# ==================== BASIC FEATURES ====================

def extract_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract basic features: length and word count

    Args:
        df: DataFrame with question1 and question2 columns

    Returns:
        DataFrame with basic features added
    """
    logger.info("Extracting basic features...")

    # Character lengths
    df['q1_len'] = df['question1'].str.len()
    df['q2_len'] = df['question2'].str.len()

    # Word counts
    df['q1_num_words'] = df['question1'].apply(lambda x: len(str(x).split()))
    df['q2_num_words'] = df['question2'].apply(lambda x: len(str(x).split()))

    logger.info(f"Basic features extracted: q1_len, q2_len, q1_num_words, q2_num_words")
    return df


def common_words(row):
    """Count common words between two questions"""
    w1 = set(map(lambda word: word.lower().strip(), str(row['question1']).split()))
    w2 = set(map(lambda word: word.lower().strip(), str(row['question2']).split()))
    return len(w1 & w2)


def total_words(row):
    """Count total unique words in both questions"""
    w1 = set(map(lambda word: word.lower().strip(), str(row['question1']).split()))
    w2 = set(map(lambda word: word.lower().strip(), str(row['question2']).split()))
    return len(w1) + len(w2)


def extract_word_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract word-based features

    Args:
        df: DataFrame with question1 and question2 columns

    Returns:
        DataFrame with word features added
    """
    logger.info("Extracting word features...")

    df['word_common'] = df.apply(common_words, axis=1)
    df['word_total'] = df.apply(total_words, axis=1)

    logger.info(f"Word features extracted: word_common, word_total")
    return df


# ==================== TOKEN FEATURES ====================

def fetch_token_features(row):
    """
    Extract advanced token-based features
    - cwc: common word count ratios
    - csc: common stop word count ratios
    - ctc: common token count ratios
    - last_word_eq, first_word_eq: binary features
    """
    q1 = str(row['question1'])
    q2 = str(row['question2'])

    SAFE_DIV = 0.0001
    STOP_WORDS = set(stopwords.words('english'))

    token_features = [0.0] * 8

    # Convert to tokens
    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return token_features

    # Get non-stopwords
    q1_words = set([word for word in q1_tokens if word not in STOP_WORDS])
    q2_words = set([word for word in q2_tokens if word not in STOP_WORDS])

    # Get stopwords
    q1_stops = set([word for word in q1_tokens if word in STOP_WORDS])
    q2_stops = set([word for word in q2_tokens if word in STOP_WORDS])

    # Common word counts
    common_word_count = len(q1_words.intersection(q2_words))
    common_stop_count = len(q1_stops.intersection(q2_stops))
    common_token_count = len(set(q1_tokens).intersection(set(q2_tokens)))

    # Calculate ratios
    token_features[0] = common_word_count / (min(len(q1_words), len(q2_words)) + SAFE_DIV)
    token_features[1] = common_word_count / (max(len(q1_words), len(q2_words)) + SAFE_DIV)
    token_features[2] = common_stop_count / (min(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    token_features[3] = common_stop_count / (max(len(q1_stops), len(q2_stops)) + SAFE_DIV)
    token_features[4] = common_token_count / (min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)
    token_features[5] = common_token_count / (max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV)

    # Last and first word features
    token_features[6] = int(q1_tokens[-1] == q2_tokens[-1])
    token_features[7] = int(q1_tokens[0] == q2_tokens[0])

    return token_features


def extract_token_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract token-based features

    Args:
        df: DataFrame with question1 and question2 columns

    Returns:
        DataFrame with token features added
    """
    logger.info("Extracting token features...")

    token_features = df.apply(fetch_token_features, axis=1)

    df['cwc_min'] = list(map(lambda x: x[0], token_features))
    df['cwc_max'] = list(map(lambda x: x[1], token_features))
    df['csc_min'] = list(map(lambda x: x[2], token_features))
    df['csc_max'] = list(map(lambda x: x[3], token_features))
    df['ctc_min'] = list(map(lambda x: x[4], token_features))
    df['ctc_max'] = list(map(lambda x: x[5], token_features))
    df['last_word_eq'] = list(map(lambda x: x[6], token_features))
    df['first_word_eq'] = list(map(lambda x: x[7], token_features))

    logger.info(f"Token features extracted: cwc_min, cwc_max, csc_min, csc_max, ctc_min, ctc_max, last_word_eq, first_word_eq")
    return df


# ==================== LENGTH FEATURES ====================

def fetch_length_features(row):
    """
    Extract length-based features including longest common substring
    """
    q1 = str(row['question1'])
    q2 = str(row['question2'])

    length_features = [0.0] * 3

    # Convert to tokens
    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return length_features

    # Absolute length difference
    length_features[0] = abs(len(q1_tokens) - len(q2_tokens))

    # Average token length
    length_features[1] = (len(q1_tokens) + len(q2_tokens)) / 2

    # Longest common substring ratio (guard against empty results)
    try:
        strs = list(distance.lcsubstrings(q1, q2))
        min_len = min(len(q1), len(q2))
        if len(strs) > 0 and min_len > 0:
            length_features[2] = len(strs[0]) / (min_len + 1)
        else:
            length_features[2] = 0.0
    except Exception:
        # If lcsubstrings fails for any reason, default to 0
        length_features[2] = 0.0

    return length_features


def extract_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract length-based features

    Args:
        df: DataFrame with question1 and question2 columns

    Returns:
        DataFrame with length features added
    """
    logger.info("Extracting length features...")

    length_features = df.apply(fetch_length_features, axis=1)

    df['abs_len_diff'] = list(map(lambda x: x[0], length_features))
    df['mean_len'] = list(map(lambda x: x[1], length_features))
    df['longest_substr_ratio'] = list(map(lambda x: x[2], length_features))

    logger.info(f"Length features extracted: abs_len_diff, mean_len, longest_substr_ratio")
    return df


# ==================== FUZZY FEATURES ====================

def fetch_fuzzy_features(row):
    """
    Extract fuzzy matching features using fuzzywuzzy
    """
    q1 = str(row['question1'])
    q2 = str(row['question2'])

    fuzzy_features = [0.0] * 4

    # fuzz_ratio: Simple character-by-character comparison
    fuzzy_features[0] = fuzz.QRatio(q1, q2)

    # fuzz_partial_ratio: Substring matching
    fuzzy_features[1] = fuzz.partial_ratio(q1, q2)

    # token_sort_ratio: Sort tokens alphabetically then compare
    fuzzy_features[2] = fuzz.token_sort_ratio(q1, q2)

    # token_set_ratio: Unique words comparison
    fuzzy_features[3] = fuzz.token_set_ratio(q1, q2)

    return fuzzy_features


def extract_fuzzy_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract fuzzy matching features

    Args:
        df: DataFrame with question1 and question2 columns

    Returns:
        DataFrame with fuzzy features added
    """
    logger.info("Extracting fuzzy features...")

    fuzzy_features = df.apply(fetch_fuzzy_features, axis=1)

    df['fuzz_ratio'] = list(map(lambda x: x[0], fuzzy_features))
    df['fuzz_partial_ratio'] = list(map(lambda x: x[1], fuzzy_features))
    df['token_sort_ratio'] = list(map(lambda x: x[2], fuzzy_features))
    df['token_set_ratio'] = list(map(lambda x: x[3], fuzzy_features))

    logger.info(f"Fuzzy features extracted: fuzz_ratio, fuzz_partial_ratio, token_sort_ratio, token_set_ratio")
    return df


# ==================== BOW FEATURES ====================

def extract_bow_features(df, config, mode='train'):
    """
    Extract Bag of Words features
    FIXED: Handles NaN values properly
    """
    logger.info(f"Extracting BOW features (mode={mode})...")
    
    bow_config = config['features']['bow']
    max_features = bow_config['max_features']
    
    # ✅ FIX 1: Fill NaN values with empty strings BEFORE extraction
    df['question1'] = df['question1'].fillna('')
    df['question2'] = df['question2'].fillna('')
    
    # ✅ FIX 2: Convert to string to ensure no non-string types
    df['question1'] = df['question1'].astype(str)
    df['question2'] = df['question2'].astype(str)
    
    # Combine all questions
    questions = list(df['question1']) + list(df['question2'])
    
    # ✅ FIX 3: Remove empty strings
    questions = [q if q.strip() else 'empty' for q in questions]
    
    if mode == 'train':
        # Fit vectorizer on training data
        cv = CountVectorizer(max_features=max_features)
        q_bow = cv.fit_transform(questions).toarray()
        
        # Save vectorizer
        vectorizer_path = config['api']['vectorizer_path']
        Path(vectorizer_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(cv, vectorizer_path)
        logger.info(f"Vectorizer saved to {vectorizer_path}")
        
    else:  # test mode
        # Load pre-fitted vectorizer
        vectorizer_path = config['api']['vectorizer_path']
        cv = joblib.load(vectorizer_path)
        q_bow = cv.transform(questions).toarray()
        logger.info(f"Vectorizer loaded from {vectorizer_path}")
    
    # Split back into q1 and q2
    n = len(df)
    q1_bow = q_bow[:n]
    q2_bow = q_bow[n:]
    
    # Create DataFrame
    temp_df1 = pd.DataFrame(q1_bow, index=df.index)
    temp_df2 = pd.DataFrame(q2_bow, index=df.index)
    bow_df = pd.concat([temp_df1, temp_df2], axis=1)
    
    logger.info(f"BOW features extracted: {bow_df.shape[1]} features ({max_features} per question)")
    
    return bow_df, cv


# ==================== MAIN PIPELINE ====================

def build_features(df: pd.DataFrame, config_path: str = "src/config/config.yaml", mode='train'):
    """
    Build all features from preprocessed data

    Args:
        df: Preprocessed DataFrame
        config_path: Path to configuration file
        mode: 'train' to fit vectorizer, 'test' to transform only

    Returns:
        DataFrame with all features
    """
    logger.info("="*60)
    logger.info("Starting Feature Engineering Pipeline")
    logger.info("="*60)

    # Load configuration
    config = load_config(config_path)

    # Make a copy
    df_features = df.copy()

    # Extract basic features
    df_features = extract_basic_features(df_features)

    # Extract word features
    df_features = extract_word_features(df_features)

    # Extract token features
    df_features = extract_token_features(df_features)

    # Extract length features
    df_features = extract_length_features(df_features)

    # Extract fuzzy features
    df_features = extract_fuzzy_features(df_features)

    # Store questions for BOW
    ques_df = df_features[['question1', 'question2']]

    # Drop non-feature columns
    final_df = df_features.drop(columns=['id', 'qid1', 'qid2', 'question1', 'question2'])

    logger.info(f"Engineered features shape: {final_df.shape}")

    # Extract BOW features
    bow_df, vectorizer = extract_bow_features(ques_df, config, mode=mode)

    # Concatenate all features
    final_df = pd.concat([final_df, bow_df], axis=1)

    logger.info(f"Final features shape: {final_df.shape}")

    # Save features
    output_path = config['paths']['features_data']
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    logger.info(f"Features saved to {output_path}")

    logger.info("="*60)
    logger.info("Feature Engineering Completed Successfully! ✓")
    logger.info("="*60)

    return final_df


def main():
    """Main function for standalone execution"""
    try:
        logger.info("="*60)
        logger.info("Starting Feature Engineering Pipeline")
        logger.info("="*60)

        # Load configuration
        config = load_config()
        processed_data_path = config['paths']['processed_data']

        # Load processed data
        logger.info(f"Loading processed data from {processed_data_path}")
        df = pd.read_csv(processed_data_path)
        logger.info(f"Loaded data shape: {df.shape}")

        # Build features
        df_features = build_features(df, mode='train')

        logger.info(f"Feature matrix shape: {df_features.shape}")
        logger.info(f"Total features: {df_features.shape[1]}")

        # Feature summary
        logger.info("\nFeature Summary:")
        logger.info(f"- Basic features: 4")
        logger.info(f"- Word features: 2")
        logger.info(f"- Token features: 8")
        logger.info(f"- Length features: 3")
        logger.info(f"- Fuzzy features: 4")
        logger.info(f"- BOW features: {df_features.shape[1] - 22}")
        logger.info(f"- Target: 1 (is_duplicate)")

        logger.info("="*60)
        logger.info("Feature Engineering Pipeline Completed Successfully! ✓")
        logger.info("="*60)

        return df_features

    except Exception as e:
        logger.error(f"Feature engineering pipeline failed: {e}")
        raise


if __name__ == "__main__":
    df = main()
    print(f"\nFeatures shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
