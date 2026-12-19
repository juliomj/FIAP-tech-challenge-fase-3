import os
from pathlib import Path

# Diretórios base. Por padrão são relativos à raiz do repositório; no Airflow são
# apontados para os volumes compartilhados por variáveis de ambiente.
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = DATA_DIR / "runs"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models"))
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", "./docs/reports"))

KAGGLE_DATASET = "saharalaa/medical-abstracts-tc-corpus"

TRAIN_FILE = "medical_tc_train.csv"
TEST_FILE = "medical_tc_test.csv"
LABELS_FILE = "medical_tc_labels.csv"
RAW_FILES = (TRAIN_FILE, TEST_FILE, LABELS_FILE)

TRAIN_CLEAN_FILE = "train_clean.csv"
TEST_CLEAN_FILE = "test_clean.csv"
LABELS_CLEAN_FILE = "labels.csv"
REJECTED_FILE = "rejected.csv"

MODEL_FILE = "urgency_model.npz"
MODEL_METADATA_FILE = "model_metadata.json"
METRICS_FILE = "metrics.json"
REPORT_FILE = "model_report.md"

# Arquivos intermediários de uma execução (passados entre as tasks do Airflow).
PIPELINE_FILE = "pipeline.joblib"
CV_TABLE_FILE = "cv_table.json"

TEXT_COL = "medical_abstract"
LABEL_COL = "condition_label"
LABEL_NAME_COL = "condition_name"
CLEAN_COL = "text_clean"

SPLIT_COLUMNS = frozenset({LABEL_COL, TEXT_COL})
LABELS_COLUMNS = frozenset({LABEL_COL, LABEL_NAME_COL})
VALID_LABELS = frozenset({1, 2, 3, 4, 5})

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

MIN_TOKENS = 5

# Passos de limpeza como dados: o mesmo conjunto é aplicado no treino
# (prepare_data.clean_text) e embutido no artefato para a inferência.
CLEANING_STEPS = (
    {"op": "html_unescape"},
    {"op": "strip_accents"},
    {"op": "lower"},
    {"op": "sub", "pattern": r"https?://\S+|www\.\S+", "repl": " "},
    {"op": "sub", "pattern": r"\S+@\S+\.\S+", "repl": " "},
    {"op": "sub", "pattern": r"<[^>]+>", "repl": " "},
    # Remove só números puros; preserva termos como p53, il-6, 5-fu, covid-19.
    {"op": "sub", "pattern": r"(?<![\w-])\d+(?:[.,]\d+)*(?![\w-])", "repl": " "},
    {"op": "sub", "pattern": r"[^a-z0-9\-\s]", "repl": " "},
    {"op": "sub", "pattern": r"(?<!\w)-+|-+(?!\w)", "repl": " "},
    {"op": "sub", "pattern": r"\s+", "repl": " "},
    {"op": "strip"},
)

TFIDF_PARAMS = {
    "stop_words": "english",
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9,
    "sublinear_tf": True,
    "max_features": 100_000,
}

RANDOM_STATE = 42
CV_FOLDS = 5
CV_SCORING = "f1_macro"

URGENCY_LEVELS = ("normal", "atencao", "urgente")
URGENCY_MAP = {
    1: "urgente",
    2: "atencao",
    3: "atencao",
    4: "urgente",
    5: "normal",
}

SEARCH_SPACE = {
    "logistic_regression": {"clf__C": [1, 10, 30]},
    "complement_nb": {"clf__alpha": [0.1, 0.3, 1.0]},
    "linear_svc_calibrated": {"clf__estimator__C": [0.1, 0.5, 1.0]},
}

ARTIFACT_FORMAT_VERSION = 1

# Textos sintéticos usados como auto-teste embutido no artefato: exercitam a
# limpeza (HTML, URL, acentos, números, termos com hífen) e a inferência.
GOLDEN_TEXTS = (
    "Randomized trial of chemotherapy in patients with metastatic breast cancer.",
    "Acute myocardial infarction: mortality after primary angioplasty (p < 0.05), "
    "see http://example.org <b>full text</b>.",
    "Café-induced gastric ulcer and bleeding in 45 adults; IL-6 and p53 expression.",
    "Seizure control with levetiracetam in children with epilepsy and brain lesions.",
    "Chronic inflammation and tissue necrosis after implant surgery in rats.",
    "Bacterial infection and sepsis in hospitalized patients with fever.",
)
MIN_GOLDEN_SAMPLES = 3
