from __future__ import annotations

import html
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

from model.config import (
    CLEAN_COL,
    CLEANING_STEPS,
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
    TRAIN_CLEAN_FILE,
    TRAIN_FILE,
    VALID_LABELS,
)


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


def _compile_steps(steps) -> tuple:
    compiled = []
    for step in steps:
        op = step["op"]
        pattern = re.compile(step["pattern"]) if op == "sub" else None
        compiled.append((op, pattern, step.get("repl")))
    return tuple(compiled)


_STEPS = _compile_steps(CLEANING_STEPS)


def clean_text(text: str) -> str:
    """Normaliza um resumo para modelos clássicos de NLP (sem stopwords/stemming).

    Interpreta `CLEANING_STEPS`, o mesmo conjunto de passos embutido no artefato
    do modelo, o que garante a mesma limpeza no treino e na inferência.
    """
    for op, pattern, repl in _STEPS:
        if op == "html_unescape":
            text = html.unescape(text)
        elif op == "strip_accents":
            decomposed = unicodedata.normalize("NFKD", text)
            text = "".join(c for c in decomposed if not unicodedata.combining(c))
        elif op == "lower":
            text = text.lower()
        elif op == "sub":
            text = pattern.sub(repl, text)
        elif op == "strip":
            text = text.strip()
        else:
            raise ValueError(f"operação de limpeza desconhecida: {op}")
    return text


def clean_texts(texts) -> list[str]:
    return [clean_text(t) for t in texts]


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
    if not rejected.empty:
        print(rejected.groupby(["split", "reason"]).size().to_string())
    return train, test, labels, rejected


def atomic_write(path: Path, writer) -> None:
    """Escreve em arquivo temporário e substitui o destino, evitando arquivos parciais."""
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def save_processed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    labels: pd.DataFrame,
    rejected: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    atomic_write(processed_dir / TRAIN_CLEAN_FILE, lambda p: train.to_csv(p, index=False))
    atomic_write(processed_dir / TEST_CLEAN_FILE, lambda p: test.to_csv(p, index=False))
    atomic_write(processed_dir / LABELS_CLEAN_FILE, lambda p: labels.to_csv(p, index=False))
    atomic_write(processed_dir / REJECTED_FILE, lambda p: rejected.to_csv(p, index=False))
    return processed_dir


def run_pipeline(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR):
    """Download (se necessário), validação, limpeza e gravação em `processed_dir`.

    Idempotente: reexecutar com os mesmos dados de entrada produz os mesmos
    arquivos em `processed_dir`.
    """
    download_dataset(raw_dir)
    train, test, labels, rejected = prepare_data(raw_dir)
    save_processed(train, test, labels, rejected, processed_dir)
    return train, test, labels, rejected


if __name__ == "__main__":
    run_pipeline()
