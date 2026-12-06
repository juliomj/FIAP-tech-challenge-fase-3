from pathlib import Path

DATA_DIR = Path("./data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

KAGGLE_DATASET = "saharalaa/medical-abstracts-tc-corpus"

TRAIN_FILE = "medical_tc_train.csv"
TEST_FILE = "medical_tc_test.csv"
LABELS_FILE = "medical_tc_labels.csv"
RAW_FILES = (TRAIN_FILE, TEST_FILE, LABELS_FILE)

TRAIN_CLEAN_FILE = "train_clean.csv"
TEST_CLEAN_FILE = "test_clean.csv"
LABELS_CLEAN_FILE = "labels.csv"
REJECTED_FILE = "rejected.csv"
VECTORIZER_FILE = "tfidf_vectorizer.joblib"

TEXT_COL = "medical_abstract"
LABEL_COL = "condition_label"
LABEL_NAME_COL = "condition_name"
CLEAN_COL = "text_clean"

SPLIT_COLUMNS = frozenset({LABEL_COL, TEXT_COL})
LABELS_COLUMNS = frozenset({LABEL_COL, LABEL_NAME_COL})
VALID_LABELS = frozenset({1, 2, 3, 4, 5})

MIN_TOKENS = 5

TFIDF_PARAMS = {
    "stop_words": "english",
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9,
    "sublinear_tf": True,
    "max_features": 100_000,
}

REJECTED_COLUMNS = [
    "split",
    "reason",
    "source_row",
    LABEL_COL,
    "train_label",
    "exact_raw_match",
    TEXT_COL,
    CLEAN_COL,
]
