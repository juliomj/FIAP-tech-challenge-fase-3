"""Etapas do treinamento como funções independentes, usadas pela DAG do Airflow.

    carregar -> preparar -> treinar -> avaliar -> salvar

As etapas só encadeiam as funções de `prepare_data`, `train_model` e
`export_model`: a lógica de dados, seleção, avaliação e exportação continua nesses
módulos, e `python -m model.train_model` segue produzindo o mesmo resultado.

Cada etapa lê suas entradas do disco e grava suas saídas no disco, porque as tasks
do Airflow rodam em processos separados e não compartilham memória. Os arquivos
intermediários de uma execução ficam em `RUNS_DIR/<run_id>/` (`pipeline.joblib`,
`cv_table.json` e `metrics.json`) e são removidos quando o artefato é salvo. O
pipeline intermediário usa joblib (pickle) e só é lido pelas próprias etapas; o
artefato publicado para a API continua sendo o `.npz`, lido sem pickle.

Cada função devolve um resumo pequeno e serializável em JSON (vira XCom no
Airflow). Fora do Airflow, as mesmas etapas podem ser executadas pela linha de
comando:

    python -m model.pipeline all --run-id local
    python -m model.pipeline treinar --run-id local
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from model.config import (
    CV_SCORING,
    CV_TABLE_FILE,
    LABEL_COL,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    PIPELINE_FILE,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    RUNS_DIR,
    TEXT_COL,
)
from model.prepare_data import (
    atomic_write,
    download_dataset,
    load_raw,
    prepare_data,
    save_processed,
)
from model.train_model import (
    build_metadata,
    build_report,
    compute_metrics,
    load_processed,
    save_artifacts,
    select_model,
)
from model.urgency_model import UrgencyClassifier


class QualityGateError(RuntimeError):
    """O modelo avaliado não atingiu o mínimo exigido; o artefato não é publicado."""


def run_dir_for(run_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Diretório dos arquivos intermediários de uma execução.

    O `run_id` do Airflow contém caracteres como `:` e `+`; eles são substituídos
    para que o nome seja válido em qualquer sistema de arquivos.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("._")
    if not safe:
        raise ValueError("run_id inválido")
    return Path(runs_dir) / safe


def load_data(raw_dir: Path = RAW_DIR) -> dict:
    """Carregamento: baixa o dataset (se ainda não existe) e valida o esquema."""
    raw_dir = Path(raw_dir)
    download_dataset(raw_dir)
    train, test, labels = load_raw(raw_dir)
    return {
        "raw_dir": str(raw_dir),
        "train_rows": len(train),
        "test_rows": len(test),
        "labels": len(labels),
    }


def prepare(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict:
    """Preparação: limpeza, filtros e gravação em `processed_dir`."""
    train, test, labels, rejected = prepare_data(raw_dir)
    save_processed(train, test, labels, rejected, processed_dir)
    by_reason = rejected.groupby(["split", "reason"]).size()
    return {
        "processed_dir": str(processed_dir),
        "train_rows": len(train),
        "test_rows": len(test),
        "rejected": {f"{split}/{reason}": int(n) for (split, reason), n in by_reason.items()},
    }


def train(
    run_id: str,
    processed_dir: Path = PROCESSED_DIR,
    runs_dir: Path = RUNS_DIR,
) -> dict:
    """Treino: busca em grade com validação cruzada e reajuste do vencedor no treino."""
    train_df, _, _ = load_processed(processed_dir)
    pipeline, cv_table = select_model(train_df[TEXT_COL], train_df[LABEL_COL])

    run_dir = run_dir_for(run_id, runs_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(run_dir / PIPELINE_FILE, lambda p: joblib.dump(pipeline, p))
    cv_records = json.dumps(cv_table.to_dict(orient="records"), indent=2)
    atomic_write(run_dir / CV_TABLE_FILE, lambda p: Path(p).write_text(cv_records, "utf-8"))

    best = cv_table.iloc[0]
    return {
        "run_dir": str(run_dir),
        "model_family": str(best["model"]),
        "best_params": json.loads(best["best_params"]),
        f"cv_{CV_SCORING}_mean": float(best[f"cv_{CV_SCORING}_mean"]),
    }


def _load_run(run_dir: Path) -> tuple:
    paths = [run_dir / PIPELINE_FILE, run_dir / CV_TABLE_FILE]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"arquivos da execução ausentes {missing}; execute o treino antes")
    pipeline = joblib.load(paths[0])
    cv_table = pd.DataFrame(json.loads(paths[1].read_text("utf-8")))
    return pipeline, cv_table


def summarize(metrics: dict) -> dict:
    label = metrics["test"]["label"]["report"]
    urgency = metrics["test"]["urgency"]["report"]
    return {
        "label_macro_f1": float(label["macro avg"]["f1-score"]),
        "urgency_macro_f1": float(urgency["macro avg"]["f1-score"]),
        "urgency_accuracy": float(urgency["accuracy"]),
        "urgente_recall": float(urgency.get("urgente", {}).get("recall", 0.0)),
        "baseline_label_macro_f1": float(metrics["baseline"]["label_macro_f1"]),
        "baseline_urgency_macro_f1": float(metrics["baseline"]["urgency_macro_f1"]),
    }


def check_quality(summary: dict, min_urgency_macro_f1: float = 0.0) -> None:
    """Falha se o modelo não supera o baseline ou não atinge o mínimo configurado."""
    problems = []
    if summary["label_macro_f1"] <= summary["baseline_label_macro_f1"]:
        problems.append("macro-F1 de condition_label não supera o baseline")
    if summary["urgency_macro_f1"] <= summary["baseline_urgency_macro_f1"]:
        problems.append("macro-F1 de urgência não supera o baseline")
    if summary["urgency_macro_f1"] < min_urgency_macro_f1:
        problems.append(
            f"macro-F1 de urgência {summary['urgency_macro_f1']:.3f} "
            f"abaixo do mínimo {min_urgency_macro_f1:.3f}"
        )
    if problems:
        raise QualityGateError("; ".join(problems))


def evaluate_model(
    run_id: str,
    processed_dir: Path = PROCESSED_DIR,
    runs_dir: Path = RUNS_DIR,
    min_urgency_macro_f1: float = 0.0,
) -> dict:
    """Avaliação: métricas no teste (uma única vez), baseline e critério mínimo.

    As métricas são gravadas antes da verificação, para que fiquem disponíveis na
    pasta da execução mesmo quando o modelo é reprovado.
    """
    run_dir = run_dir_for(run_id, runs_dir)
    train_df, test_df, label_names = load_processed(processed_dir)
    pipeline, cv_table = _load_run(run_dir)
    model = UrgencyClassifier(pipeline, label_names)

    metrics = compute_metrics(model, cv_table, train_df, test_df, label_names)
    metrics_json = json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=False)
    atomic_write(run_dir / METRICS_FILE, lambda p: Path(p).write_text(metrics_json, "utf-8"))

    summary = summarize(metrics)
    check_quality(summary, min_urgency_macro_f1)
    return summary


def _current_version(models_dir: Path) -> str | None:
    path = Path(models_dir) / MODEL_METADATA_FILE
    try:
        return json.loads(path.read_text("utf-8")).get("model_version")
    except (OSError, ValueError):
        return None


def save(
    run_id: str,
    processed_dir: Path = PROCESSED_DIR,
    runs_dir: Path = RUNS_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Salvamento: exporta e verifica o `.npz`, grava metadados e relatório."""
    run_dir = run_dir_for(run_id, runs_dir)
    metrics_path = run_dir / METRICS_FILE
    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} ausente; execute a avaliação antes")

    train_df, test_df, label_names = load_processed(processed_dir)
    pipeline, cv_table = _load_run(run_dir)
    metrics = json.loads(metrics_path.read_text("utf-8"))
    model = UrgencyClassifier(pipeline, label_names)

    metadata = build_metadata(model, cv_table, len(train_df), len(test_df), label_names)
    metadata["training_run_id"] = run_id
    metadata["trained_at"] = datetime.now(UTC).isoformat(timespec="seconds")

    previous = _current_version(models_dir)
    save_artifacts(
        model,
        metadata["model_family"],
        metrics,
        metadata,
        build_report(metrics, cv_table, metadata),
        test_df[TEXT_COL],
        models_dir,
        reports_dir,
    )
    shutil.rmtree(run_dir, ignore_errors=True)

    return {
        "artifact": str(Path(models_dir) / MODEL_FILE),
        "model_version": metadata["model_version"],
        "sha256": metadata["sha256"],
        "previous_model_version": previous,
        "version_changed": previous != metadata["model_version"],
        "trained_at": metadata["trained_at"],
    }


STEPS = ("carregar", "preparar", "treinar", "avaliar", "salvar")


def run_all(run_id: str, min_urgency_macro_f1: float = 0.0) -> dict:
    """Executa as cinco etapas em sequência, como a DAG."""
    return {
        "carregar": load_data(),
        "preparar": prepare(),
        "treinar": train(run_id),
        "avaliar": evaluate_model(run_id, min_urgency_macro_f1=min_urgency_macro_f1),
        "salvar": save(run_id),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Etapas do treinamento do modelo de urgência.")
    parser.add_argument("etapa", choices=(*STEPS, "all"))
    parser.add_argument("--run-id", default="local", help="identifica a pasta da execução")
    parser.add_argument("--min-urgency-macro-f1", type=float, default=0.0)
    args = parser.parse_args(argv)

    if args.etapa == "all":
        result = run_all(args.run_id, args.min_urgency_macro_f1)
    elif args.etapa == "carregar":
        result = load_data()
    elif args.etapa == "preparar":
        result = prepare()
    elif args.etapa == "treinar":
        result = train(args.run_id)
    elif args.etapa == "avaliar":
        result = evaluate_model(args.run_id, min_urgency_macro_f1=args.min_urgency_macro_f1)
    else:
        result = save(args.run_id)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
