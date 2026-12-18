from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from model.config import (
    CV_FOLDS,
    CV_SCORING,
    LABEL_COL,
    LABEL_NAME_COL,
    LABELS_CLEAN_FILE,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORT_FILE,
    REPORTS_DIR,
    SEARCH_SPACE,
    TEST_CLEAN_FILE,
    TEXT_COL,
    TFIDF_PARAMS,
    TRAIN_CLEAN_FILE,
    URGENCY_LEVELS,
    URGENCY_MAP,
)
from model.export_model import export_artifact, verify_artifact
from model.prepare_data import atomic_write, clean_texts
from model.urgency_model import UrgencyClassifier

ESTIMATORS = {
    "logistic_regression": lambda: LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "complement_nb": lambda: ComplementNB(),
    "linear_svc_calibrated": lambda: CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", random_state=RANDOM_STATE), cv=3
    ),
}

LIMITATIONS = """\
1. **A urgência não tem verdade de campo.** `condition_label` descreve o assunto do resumo, não a gravidade. O mapeamento label -> urgência é uma regra assumida pelo projeto, sem validação clínica; as métricas de urgência medem fidelidade a essa regra.
2. **O alvo de urgência é função do label.** O erro de urgência é herdado do erro de classificação em 5 classes; confusões entre labels que mapeiam para o mesmo nível não geram erro de urgência.
3. **Domínio.** O modelo foi treinado em resumos de literatura científica em inglês, não em queixas de pacientes, prontuários ou texto de triagem.
4. **Rótulo único e ruidoso.** Resumos que tratam de mais de uma condição recebem uma única categoria, e a classe `general pathological conditions` é heterogênea e a maior do corpus.
5. **Modelo bag-of-words.** TF-IDF não captura contexto nem negação (por exemplo, "sem evidência de tumor").
6. **Assimetria de erros.** Prever `normal` para um texto `urgente` é o erro mais custoso; o recall da classe `urgente` deve ser acompanhado de perto.
7. **Uso.** Projeto acadêmico/experimental. A saída não deve ser usada para triagem, diagnóstico ou decisão clínica real.
"""  # noqa: E501


def load_processed(processed_dir: Path = PROCESSED_DIR):
    processed_dir = Path(processed_dir)
    paths = [processed_dir / f for f in (TRAIN_CLEAN_FILE, TEST_CLEAN_FILE, LABELS_CLEAN_FILE)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"arquivos ausentes {missing}; execute run_pipeline() antes")
    train, test, labels = (pd.read_csv(p) for p in paths)
    label_names = dict(zip(labels[LABEL_COL].astype(int), labels[LABEL_NAME_COL], strict=False))
    return train, test, label_names


def build_pipeline(estimator, memory=None) -> Pipeline:
    return Pipeline(
        [
            ("clean", FunctionTransformer(clean_texts)),
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf", estimator),
        ],
        memory=memory,
    )


def select_model(X: pd.Series, y: pd.Series) -> tuple[Pipeline, pd.DataFrame]:
    """Busca em grade por família de modelo, com CV estratificada só no treino."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, searches = [], {}

    with tempfile.TemporaryDirectory() as cache_dir:
        for name, make_estimator in ESTIMATORS.items():
            search = GridSearchCV(
                build_pipeline(make_estimator(), memory=cache_dir),
                SEARCH_SPACE[name],
                scoring=CV_SCORING,
                cv=cv,
                n_jobs=-1,
            )
            search.fit(X, y)
            searches[name] = search
            rows.append(
                {
                    "model": name,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                    f"cv_{CV_SCORING}_mean": search.best_score_,
                    f"cv_{CV_SCORING}_std": search.cv_results_["std_test_score"][
                        search.best_index_
                    ],  # noqa: E501
                }
            )

        cv_table = pd.DataFrame(rows).sort_values(f"cv_{CV_SCORING}_mean", ascending=False)
        best_name = cv_table.iloc[0]["model"]
        best = searches[best_name].best_estimator_
        best.set_params(memory=None)

    cv_table = cv_table.reset_index(drop=True)
    return best, cv_table


def _per_class_report(y_true, y_pred, classes, names) -> tuple[dict, list[list[int]]]:
    report = classification_report(
        y_true, y_pred, labels=classes, target_names=names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    return report, matrix


def evaluate(model: UrgencyClassifier, texts: pd.Series, y_true: pd.Series) -> dict:
    y_pred = model.predict_label(texts)
    classes = [int(c) for c in model.classes_]
    names = [model.label_names[c] for c in classes]
    label_report, label_cm = _per_class_report(y_true, y_pred, classes, names)

    urg_true = model.map_urgency(y_true)
    urg_pred = model.map_urgency(y_pred)
    levels = list(model.urgency_levels)
    urg_report, urg_cm = _per_class_report(urg_true, urg_pred, levels, levels)

    return {
        "label": {"classes": names, "report": label_report, "confusion_matrix": label_cm},
        "urgency": {"classes": levels, "report": urg_report, "confusion_matrix": urg_cm},
    }


def baseline_metrics(train: pd.DataFrame, test: pd.DataFrame, label_names: dict) -> dict:
    dummy = DummyClassifier(strategy="most_frequent").fit(train[TEXT_COL], train[LABEL_COL])
    y_pred = dummy.predict(test[TEXT_COL])
    urg_true = [URGENCY_MAP[int(v)] for v in test[LABEL_COL]]
    urg_pred = [URGENCY_MAP[int(v)] for v in y_pred]
    return {
        "label_macro_f1": classification_report(
            test[LABEL_COL], y_pred, output_dict=True, zero_division=0
        )["macro avg"]["f1-score"],
        "urgency_macro_f1": classification_report(
            urg_true, urg_pred, output_dict=True, zero_division=0
        )["macro avg"]["f1-score"],
    }


def _md_report_table(report: dict, classes: list[str]) -> str:
    lines = [
        "| classe | precision | recall | f1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in [*classes, "macro avg", "weighted avg"]:
        r = report[key]
        lines.append(
            f"| {key} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |"  # noqa: E501
        )
    return "\n".join(lines)


def _md_confusion(matrix: list[list[int]], classes: list[str]) -> str:
    lines = [
        "| real \\ previsto | " + " | ".join(classes) + " |",
        "|---|" + "---:|" * len(classes),
    ]
    for name, row in zip(classes, matrix, strict=False):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def build_report(metrics: dict, cv_table: pd.DataFrame, metadata: dict) -> str:
    lab, urg, base = metrics["test"]["label"], metrics["test"]["urgency"], metrics["baseline"]
    lab_acc = lab["report"]["accuracy"]
    urg_acc = urg["report"]["accuracy"]
    return f"""# Relatório do modelo

Modelo selecionado: **{metadata["model_family"]}** (`{json.dumps(metadata["best_params"], sort_keys=True)}`)
Treino: {metadata["n_train"]} amostras | Teste: {metadata["n_test"]} amostras

## Seleção por validação cruzada ({CV_FOLDS} folds, métrica `{CV_SCORING}`, somente treino)

```
{cv_table.to_string(index=False)}
```

## Desempenho no teste: `condition_label` (5 classes)

Acurácia: {lab_acc:.3f}

{_md_report_table(lab["report"], lab["classes"])}

{_md_confusion(lab["confusion_matrix"], lab["classes"])}

## Desempenho no teste: `urgencia` (3 níveis, derivada do label previsto)

Acurácia: {urg_acc:.3f}

{_md_report_table(urg["report"], urg["classes"])}

{_md_confusion(urg["confusion_matrix"], urg["classes"])}

## Baseline (classe majoritária)

- macro-F1 de `condition_label`: {base["label_macro_f1"]:.3f}
- macro-F1 de `urgencia`: {base["urgency_macro_f1"]:.3f}

## Limitações

{LIMITATIONS}"""  # noqa: E501


def _write_text(path: Path, content: str) -> None:
    atomic_write(path, lambda p: Path(p).write_text(content, encoding="utf-8"))


def save_artifacts(
    model: UrgencyClassifier,
    family: str,
    metrics: dict,
    metadata: dict,
    report: str,
    verification_texts,
    models_dir: Path,
    reports_dir: Path,
) -> None:
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = models_dir / MODEL_FILE
    metadata.update(
        export_artifact(
            model.pipeline,
            model.label_names,
            model.urgency_map,
            model.urgency_levels,
            artifact_path,
            family,
        )
    )
    metadata["artifact_verification"] = verify_artifact(
        artifact_path, model.pipeline, verification_texts
    )

    _write_text(models_dir / MODEL_METADATA_FILE, _to_json(metadata))
    _write_text(reports_dir / METRICS_FILE, _to_json(metrics))
    _write_text(reports_dir / REPORT_FILE, report)


def _to_json(obj) -> str:
    return (
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n"
    )  # noqa: E501


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"não serializável: {type(o)}")


def compute_metrics(
    model: UrgencyClassifier,
    cv_table: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    label_names: dict,
) -> dict:
    """Avalia o modelo no teste (uma única vez) e calcula o baseline."""
    return {
        "cv": cv_table.to_dict(orient="records"),
        "test": evaluate(model, test[TEXT_COL], test[LABEL_COL]),
        "baseline": baseline_metrics(train, test, label_names),
    }


def build_metadata(
    model: UrgencyClassifier,
    cv_table: pd.DataFrame,
    n_train: int,
    n_test: int,
    label_names: dict,
) -> dict:
    best = cv_table.iloc[0]
    return {
        "model_family": best["model"],
        "best_params": json.loads(best["best_params"]),
        "n_train": n_train,
        "n_test": n_test,
        "classes": [int(c) for c in model.classes_],
        "label_names": label_names,
        "urgency_map": model.urgency_map,
        "urgency_levels": list(URGENCY_LEVELS),
        "input": "texto bruto do resumo (limpeza embutida no artefato)",
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }


def run_training(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[UrgencyClassifier, dict]:
    """Seleciona, treina, avalia e salva o modelo. Idempotente para os mesmos dados."""
    train, test, label_names = load_processed(processed_dir)

    pipeline, cv_table = select_model(train[TEXT_COL], train[LABEL_COL])
    model = UrgencyClassifier(pipeline, label_names)

    metrics = compute_metrics(model, cv_table, train, test, label_names)
    metadata = build_metadata(model, cv_table, len(train), len(test), label_names)

    save_artifacts(
        model,
        metadata["model_family"],
        metrics,
        metadata,
        build_report(metrics, cv_table, metadata),
        test[TEXT_COL],
        models_dir,
        reports_dir,
    )
    return model, metrics


if __name__ == "__main__":
    run_training()
