from __future__ import annotations

import html
import os
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
from config import (
    CLEAN_COL,
    KAGGLE_DATASET,
    LABEL_COL,
    LABELS_CLEAN_FILE,
    LABELS_COLUMNS,
    LABELS_FILE,
    MIN_TOKENS,
    PROCESSED_DIR,
    RAW_DIR,
    RAW_FILES,
    REJECTED_COLUMNS,
    REJECTED_FILE,
    SPLIT_COLUMNS,
    TEST_CLEAN_FILE,
    TEST_FILE,
    TEXT_COL,
    TFIDF_PARAMS,
    TRAIN_CLEAN_FILE,
    TRAIN_FILE,
    VALID_LABELS,
    VECTORIZER_FILE,
)
from sklearn.feature_extraction.text import TfidfVectorizer


class SchemaValidationError(ValueError):
    """Dados de entrada fora do esquema esperado."""


def download_dataset(raw_dir: Path = RAW_DIR) -> Path:
    """Baixa o dataset em `raw_dir`. Não faz nada se os arquivos já existem."""
    raw_dir = Path(raw_dir)
    if all((raw_dir / f).exists() for f in RAW_FILES):
        return raw_dir

    import kagglehub

    raw_dir.mkdir(parents=True, exist_ok=True)
    kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(raw_dir))
    return raw_dir


def validate_split_schema(df: pd.DataFrame, name: str) -> None:
    """Valida colunas, tipos, nulos e domínio dos labels de treino/teste."""
    errors: list[str] = []

    cols = set(df.columns)
    if cols != SPLIT_COLUMNS:
        errors.append(f"colunas esperadas {sorted(SPLIT_COLUMNS)}, encontradas {sorted(cols)}")
    else:
        if df.empty:
            errors.append("dataframe vazio")
        if not pd.api.types.is_integer_dtype(df[LABEL_COL]):
            errors.append(f"{LABEL_COL} deve ser inteiro, é {df[LABEL_COL].dtype}")
        if not pd.api.types.is_string_dtype(df[TEXT_COL]):
            errors.append(f"{TEXT_COL} deve ser texto, é {df[TEXT_COL].dtype}")

        for col in SPLIT_COLUMNS:
            n_null = int(df[col].isna().sum())
            if n_null:
                errors.append(f"{col} possui {n_null} valores nulos")

        invalid = {int(v) for v in df[LABEL_COL].dropna().unique()} - VALID_LABELS
        if invalid:
            errors.append(
                f"{LABEL_COL} com valores fora de {sorted(VALID_LABELS)}: {sorted(invalid)}"
            )

    if errors:
        raise SchemaValidationError(f"[{name}] " + "; ".join(errors))


def validate_labels_schema(df: pd.DataFrame) -> None:
    """Valida a tabela de labels e sua consistência com `VALID_LABELS`."""
    errors: list[str] = []

    if set(df.columns) != LABELS_COLUMNS:
        errors.append(
            f"colunas esperadas {sorted(LABELS_COLUMNS)}, encontradas {sorted(df.columns)}"
        )
    else:
        if set(df[LABEL_COL]) != VALID_LABELS:
            errors.append(
                f"labels esperados {sorted(VALID_LABELS)}, encontrados {sorted(set(df[LABEL_COL]))}"
            )
        if df[LABEL_COL].duplicated().any():
            errors.append(f"{LABEL_COL} duplicado")
        if df.isna().any().any():
            errors.append("valores nulos")

    if errors:
        raise SchemaValidationError("[labels] " + "; ".join(errors))


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lê os CSVs brutos e valida o esquema de cada um."""
    raw_dir = Path(raw_dir)
    train = pd.read_csv(raw_dir / TRAIN_FILE)
    test = pd.read_csv(raw_dir / TEST_FILE)
    labels = pd.read_csv(raw_dir / LABELS_FILE)

    validate_split_schema(train, "train")
    validate_split_schema(test, "test")
    validate_labels_schema(labels)
    return train, test, labels


_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
# Remove só números puros; preserva termos como p53, il-6, 5-fu, covid-19.
_PURE_NUMBER = re.compile(r"(?<![\w-])\d+(?:[.,]\d+)*(?![\w-])")
_NON_WORD = re.compile(r"[^a-z0-9\-\s]")
_LOOSE_HYPHEN = re.compile(r"(?<!\w)-+|-+(?!\w)")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normaliza um resumo para modelos clássicos de NLP (sem stopwords/stemming)."""
    s = html.unescape(text)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = _URL.sub(" ", s)
    s = _EMAIL.sub(" ", s)
    s = _TAG.sub(" ", s)
    s = _PURE_NUMBER.sub(" ", s)
    s = _NON_WORD.sub(" ", s)
    s = _LOOSE_HYPHEN.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


def prepare_split(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Limpa um split. Devolve (mantidos, rejeitados) com o motivo de cada rejeição."""
    df = df[[LABEL_COL, TEXT_COL]].copy()
    df["source_row"] = df.index
    df[CLEAN_COL] = df[TEXT_COL].map(clean_text)

    rejected = []

    def reject(mask: pd.Series, reason: str) -> None:
        rejected.append(df[mask].assign(split=name, reason=reason))

    too_short = df[CLEAN_COL].str.split().str.len() < MIN_TOKENS
    reject(too_short, "too_short")
    df = df[~too_short]

    duplicate = df.duplicated(subset=[CLEAN_COL, LABEL_COL])
    reject(duplicate, "duplicate")
    df = df[~duplicate]

    # Mesmo texto com labels diferentes é ambíguo: descarta todas as ocorrências.
    conflict = df.duplicated(subset=[CLEAN_COL], keep=False)
    reject(conflict, "label_conflict")
    df = df[~conflict]

    return df.reset_index(drop=True), pd.concat(rejected, ignore_index=True)


def split_train_test_overlap(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa do teste os textos presentes no treino (vazamento).

    Devolve (teste_sem_sobreposição, rejeitados). Os rejeitados trazem
    `train_label` (label do mesmo texto no treino) e `exact_raw_match`
    (se o texto bruto também é idêntico, e não só o texto limpo).
    """
    train_label = train.set_index(CLEAN_COL)[LABEL_COL]
    overlap = test[CLEAN_COL].isin(train_label.index)

    rejected = test[overlap].assign(
        split="test",
        reason="train_overlap",
        train_label=lambda d: d[CLEAN_COL].map(train_label),
        exact_raw_match=lambda d: d[TEXT_COL].isin(set(train[TEXT_COL])),
    )
    return test[~overlap].reset_index(drop=True), rejected


def prepare_data(
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carrega, valida e limpa os dados. Devolve (train, test, labels, rejected)."""
    train_raw, test_raw, labels = load_raw(raw_dir)
    train, train_rej = prepare_split(train_raw, "train")
    test, test_rej = prepare_split(test_raw, "test")
    test, overlap_rej = split_train_test_overlap(train, test)

    rejected = pd.concat([train_rej, test_rej, overlap_rej], ignore_index=True)
    rejected = rejected.reindex(columns=REJECTED_COLUMNS)
    rejected["train_label"] = rejected["train_label"].astype("Int64")

    print(f"train: {len(train_raw)} -> {len(train)} | test: {len(test_raw)} -> {len(test)}")
    print(rejected.groupby(["split", "reason"]).size().to_string())
    return train, test, labels, rejected


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_PARAMS)


def vectorize(train: pd.DataFrame, test: pd.DataFrame):
    """Ajusta o TF-IDF só no treino e transforma treino e teste."""
    vec = build_vectorizer()
    X_train = vec.fit_transform(train[CLEAN_COL])
    X_test = vec.transform(test[CLEAN_COL])
    return vec, X_train, X_test


def _atomic_write(path: Path, writer) -> None:
    """Escreve em arquivo temporário e substitui o destino, evitando arquivos parciais."""
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def save_processed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    labels: pd.DataFrame,
    rejected: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    processed_dir: Path = PROCESSED_DIR,
) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write(processed_dir / TRAIN_CLEAN_FILE, lambda p: train.to_csv(p, index=False))
    _atomic_write(processed_dir / TEST_CLEAN_FILE, lambda p: test.to_csv(p, index=False))
    _atomic_write(processed_dir / LABELS_CLEAN_FILE, lambda p: labels.to_csv(p, index=False))
    _atomic_write(processed_dir / REJECTED_FILE, lambda p: rejected.to_csv(p, index=False))
    _atomic_write(processed_dir / VECTORIZER_FILE, lambda p: joblib.dump(vectorizer, p))
    return processed_dir


def run_pipeline(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR):
    """Download (se necessário), validação, limpeza, vetorização e gravação.

    Idempotente: reexecutar com os mesmos dados de entrada produz os mesmos
    arquivos em `processed_dir`.
    """
    download_dataset(raw_dir)
    train, test, labels, rejected = prepare_data(raw_dir)
    vec, X_train, X_test = vectorize(train, test)
    save_processed(train, test, labels, rejected, vec, processed_dir)
    return train, test, labels, rejected, vec, X_train, X_test


if __name__ == "__main__":
    run_pipeline()
