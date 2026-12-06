"""Exporta o pipeline treinado para um artefato autocontido (sem pickle).

O artefato é um arquivo .npz com arrays numéricos, o vocabulário e um JSON de
metadados (passos de limpeza, parâmetros do TF-IDF, classes, mapeamento de
urgência e auto-teste). A inferência só precisa de numpy e do próprio arquivo.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from model.config import (
    ARTIFACT_FORMAT_VERSION,
    CLEANING_STEPS,
    GOLDEN_TEXTS,
    MIN_GOLDEN_SAMPLES,
)
from model.prepare_data import atomic_write, clean_text

_ZIP_DATE = (2020, 1, 1, 0, 0, 0)
_HASH_EXCLUDED_KEYS = ("sha256", "model_version")


def compute_digest(meta_core: dict, arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 sobre os metadados canônicos e os arrays (exceto `meta`)."""
    h = hashlib.sha256()
    canonical = json.dumps(meta_core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    h.update(canonical.encode("ascii"))
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        h.update(name.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _check_vectorizer(vec: TfidfVectorizer) -> None:
    expected = {
        "analyzer": "word",
        "strip_accents": None,
        "preprocessor": None,
        "tokenizer": None,
        "binary": False,
        "use_idf": True,
        "smooth_idf": True,
        "norm": "l2",
        "lowercase": True,
        "vocabulary": None,
    }
    params = vec.get_params()
    diff = {k: params[k] for k, v in expected.items() if params[k] != v}
    if diff:
        raise ValueError(f"TfidfVectorizer fora do formato exportável: {diff}")


def _export_classifier(clf, n_features: int, n_classes: int):
    """Devolve (kind, arrays, probabilidades_calibradas) para classificadores lineares."""
    if isinstance(clf, LogisticRegression):
        weights = np.asarray(clf.coef_, dtype=np.float64)
        bias = np.asarray(clf.intercept_, dtype=np.float64)
        arrays, kind, calibrated = {"clf_w": weights, "clf_b": bias}, "softmax_linear", False
    elif isinstance(clf, ComplementNB):
        weights = np.asarray(clf.feature_log_prob_, dtype=np.float64)
        bias = np.zeros(weights.shape[0], dtype=np.float64)
        arrays, kind, calibrated = {"clf_w": weights, "clf_b": bias}, "softmax_linear", False
    elif isinstance(clf, CalibratedClassifierCV) and isinstance(clf.estimator, LinearSVC):
        folds = clf.calibrated_classifiers_
        arrays = {
            "clf_w": np.stack([np.asarray(f.estimator.coef_, np.float64) for f in folds]),
            "clf_b": np.stack([np.asarray(f.estimator.intercept_, np.float64) for f in folds]),
            "cal_a": np.stack([[c.a_ for c in f.calibrators] for f in folds]).astype(np.float64),
            "cal_c": np.stack([[c.b_ for c in f.calibrators] for f in folds]).astype(np.float64),
        }
        kind, calibrated = "calibrated_ovr_linear", True
    else:
        raise ValueError(f"classificador não exportável: {type(clf).__name__}")

    w = arrays["clf_w"]
    if w.shape[-2:] != (n_classes, n_features):
        raise ValueError(f"forma inesperada dos pesos: {w.shape}")
    return kind, arrays, calibrated


def _golden_samples(pipeline: Pipeline, classes: list[int], texts) -> list[dict]:
    samples = []
    for text in texts:
        if pipeline[:-1].transform([text]).nnz == 0:
            continue
        proba = pipeline.predict_proba([text])[0]
        samples.append(
            {
                "text": text,
                "cleaned": clean_text(text),
                "label": classes[int(np.argmax(proba))],
                "probabilities": [float(p) for p in proba],
            }
        )
    if len(samples) < MIN_GOLDEN_SAMPLES:
        raise ValueError(
            f"auto-teste com {len(samples)} amostras classificáveis; mínimo {MIN_GOLDEN_SAMPLES}"
        )
    return samples


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Grava .npz determinístico (datas fixas no zip) de forma atômica."""

    def writer(tmp: Path) -> None:
        with zipfile.ZipFile(tmp, "w") as zf:
            for name in sorted(arrays):
                buf = io.BytesIO()
                np.lib.format.write_array(buf, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                zf.writestr(info, buf.getvalue())

    atomic_write(path, writer)


def export_artifact(
    pipeline: Pipeline,
    label_names: dict[int, str],
    urgency_map: dict[int, str],
    urgency_levels: tuple[str, ...],
    path: Path,
    family: str,
    golden_texts=GOLDEN_TEXTS,
) -> dict:
    """Exporta o pipeline (limpeza + TF-IDF + classificador linear) para `path`."""
    vec: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    _check_vectorizer(vec)

    classes = [int(c) for c in clf.classes_]
    missing = [c for c in classes if c not in urgency_map or c not in label_names]
    if missing:
        raise ValueError(f"labels sem nome ou urgência definidos: {missing}")
    unknown = set(urgency_map.values()) - set(urgency_levels)
    if unknown:
        raise ValueError(f"níveis de urgência fora de {tuple(urgency_levels)}: {sorted(unknown)}")

    vocabulary = sorted(vec.vocabulary_, key=vec.vocabulary_.__getitem__)
    if [vec.vocabulary_[t] for t in vocabulary] != list(range(len(vocabulary))):
        raise ValueError("índices do vocabulário não são contíguos")

    kind, clf_arrays, calibrated = _export_classifier(clf, len(vocabulary), len(classes))
    arrays = {
        "idf": np.asarray(vec.idf_, dtype=np.float64),
        "vocabulary": np.frombuffer(
            json.dumps(vocabulary, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
        ),
        **clf_arrays,
    }

    meta_core = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_family": family,
        "cleaning_steps": [dict(step) for step in CLEANING_STEPS],
        "vectorizer": {
            "token_pattern": vec.token_pattern,
            "lowercase": True,
            "ngram_range": [int(n) for n in vec.ngram_range],
            "stop_words": sorted(vec.get_stop_words() or ()),
            "sublinear_tf": bool(vec.sublinear_tf),
            "n_features": len(vocabulary),
        },
        "classifier": {
            "kind": kind,
            "calibrated_probabilities": calibrated,
            "n_classes": len(classes),
        },
        "classes": [
            {"label": c, "name": label_names[c], "urgencia": urgency_map[c]} for c in classes
        ],
        "urgency_levels": list(urgency_levels),
        "golden": _golden_samples(pipeline, classes, golden_texts),
    }

    digest = compute_digest(meta_core, arrays)
    meta = {**meta_core, "sha256": digest, "model_version": f"{family}-{digest[:12]}"}
    meta_bytes = json.dumps(meta, sort_keys=True, ensure_ascii=True).encode("ascii")
    arrays["meta"] = np.frombuffer(meta_bytes, dtype=np.uint8)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_npz(path, arrays)
    return {"model_version": meta["model_version"], "sha256": digest}


def verify_artifact(path: Path, pipeline: Pipeline, texts, atol: float = 1e-9) -> dict:
    """Confere que o artefato carregado reproduz o pipeline do scikit-learn."""
    from app.errors import UnclassifiableTextError
    from app.model_artifact import load_artifact

    model = load_artifact(path)
    max_diff, compared = 0.0, 0
    for text in texts:
        try:
            got = model.predict_proba(text)
        except UnclassifiableTextError:
            continue
        expected = pipeline.predict_proba([text])[0]
        max_diff = max(max_diff, float(np.max(np.abs(got - expected))))
        compared += 1
    if compared == 0 or max_diff > atol:
        raise ValueError(f"artefato diverge do pipeline: {compared} textos, diff {max_diff:.2e}")
    return {"texts_compared": compared, "max_abs_diff": max_diff}
