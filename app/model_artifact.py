"""Carregamento e inferência do artefato do modelo.

Depende apenas de numpy e do arquivo do artefato (.npz, lido sem pickle). A
limpeza do texto, o TF-IDF, o classificador linear e o mapeamento
label -> urgência vêm todos do artefato, o que mantém o pré-processamento da
inferência idêntico ao do treino.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.errors import ModelLoadError, UnclassifiableTextError

SUPPORTED_FORMAT_VERSION = 1
GOLDEN_ATOL = 1e-6
_HASH_EXCLUDED_KEYS = ("sha256", "model_version")
_SIMPLE_OPS = frozenset({"html_unescape", "strip_accents", "lower", "strip"})


class TextCleaner:
    """Interpreta os passos de limpeza gravados no artefato."""

    def __init__(self, steps: list[dict]):
        compiled = []
        for step in steps:
            op = step["op"]
            if op == "sub":
                compiled.append((op, re.compile(step["pattern"]), step["repl"]))
            elif op in _SIMPLE_OPS:
                compiled.append((op, None, None))
            else:
                raise ModelLoadError(f"operação de limpeza desconhecida: {op}")
        self._steps = tuple(compiled)

    def __call__(self, text: str) -> str:
        for op, pattern, repl in self._steps:
            if op == "html_unescape":
                text = html.unescape(text)
            elif op == "strip_accents":
                decomposed = unicodedata.normalize("NFKD", text)
                text = "".join(c for c in decomposed if not unicodedata.combining(c))
            elif op == "lower":
                text = text.lower()
            elif op == "sub":
                text = pattern.sub(repl, text)
            else:
                text = text.strip()
        return text


class _TfidfExtractor:
    """Reproduz TfidfVectorizer (tokens, stop words, n-gramas, tf sublinear, idf, L2)."""

    def __init__(self, vocabulary: list[str], idf: np.ndarray, spec: dict):
        if len(vocabulary) != idf.shape[0] or len(vocabulary) != spec["n_features"]:
            raise ModelLoadError("vocabulário e idf inconsistentes")
        self._index = {term: i for i, term in enumerate(vocabulary)}
        self._idf = idf
        self._token = re.compile(spec["token_pattern"])
        self._lowercase = bool(spec["lowercase"])
        self._stop_words = frozenset(spec["stop_words"])
        self._ngram_range = (int(spec["ngram_range"][0]), int(spec["ngram_range"][1]))
        self._sublinear = bool(spec["sublinear_tf"])

    def transform(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        if self._lowercase:
            text = text.lower()
        tokens = self._token.findall(text)
        if self._stop_words:
            tokens = [t for t in tokens if t not in self._stop_words]

        counts: dict[int, int] = {}
        low, high = self._ngram_range
        for n in range(low, min(high, len(tokens)) + 1):
            for i in range(len(tokens) - n + 1):
                idx = self._index.get(" ".join(tokens[i : i + n]))
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1

        if not counts:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        idx = np.fromiter(counts.keys(), dtype=np.intp, count=len(counts))
        tf = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        if self._sublinear:
            tf = 1.0 + np.log(tf)
        vals = tf * self._idf[idx]
        return idx, vals / np.sqrt(np.dot(vals, vals))


class _SoftmaxLinear:
    def __init__(self, weights: np.ndarray, bias: np.ndarray):
        self._wt = np.ascontiguousarray(weights.T)  # (features, classes)
        self._bias = bias

    def predict_proba(self, idx: np.ndarray, vals: np.ndarray) -> np.ndarray:
        scores = vals @ self._wt[idx] + self._bias
        scores = scores - scores.max()
        expd = np.exp(scores)
        return expd / expd.sum()


class _CalibratedOvrLinear:
    """Média, entre folds, de LinearSVC com calibração sigmoide por classe."""

    def __init__(self, weights, bias, cal_a, cal_c):
        self._wt = np.ascontiguousarray(weights.transpose(0, 2, 1))  # (folds, features, classes)
        self._bias, self._a, self._c = bias, cal_a, cal_c

    def predict_proba(self, idx: np.ndarray, vals: np.ndarray) -> np.ndarray:
        decision = np.einsum("n,mnk->mk", vals, self._wt[:, idx, :]) + self._bias
        with np.errstate(over="ignore"):
            raw = 1.0 / (1.0 + np.exp(self._a * decision + self._c))
        total = raw.sum(axis=1, keepdims=True)
        n_classes = raw.shape[1]
        safe = np.where(total == 0, 1.0, total)
        proba = np.where(total == 0, 1.0 / n_classes, raw / safe)
        return proba.mean(axis=0)


@dataclass(frozen=True)
class Prediction:
    label: int
    label_name: str
    urgencia: str
    urgency_probability: float
    probabilities_calibrated: bool


class ArtifactModel:
    def __init__(self, meta: dict, cleaner, extractor, classifier):
        self.version: str = meta["model_version"]
        self.family: str = meta["model_family"]
        self.probabilities_calibrated: bool = bool(meta["classifier"]["calibrated_probabilities"])
        self._classes = meta["classes"]
        self._cleaner = cleaner
        self._extractor = extractor
        self._classifier = classifier

        levels = set(meta["urgency_levels"])
        if not {c["urgencia"] for c in self._classes} <= levels:
            raise ModelLoadError("urgência fora dos níveis declarados")

    @property
    def urgency_names(self) -> set[str]:
        return {c["urgencia"] for c in self._classes}

    def predict_urgency_for_label(self, label: int) -> str:
        for c in self._classes:
            if int(c["label"]) == int(label):
                return c["urgencia"]
        raise KeyError(label)

    def clean(self, text: str) -> str:
        return self._cleaner(text)

    def predict_proba(self, text: str) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("o texto deve ser str")
        idx, vals = self._extractor.transform(self._cleaner(text))
        if idx.size == 0:
            raise UnclassifiableTextError("nenhum termo reconhecido")
        return self._classifier.predict_proba(idx, vals)

    def predict(self, text: str) -> Prediction:
        proba = self.predict_proba(text)
        best = self._classes[int(np.argmax(proba))]
        urgency_probability = sum(
            float(p)
            for p, c in zip(proba, self._classes, strict=False)
            if c["urgencia"] == best["urgencia"]
        )
        return Prediction(
            label=int(best["label"]),
            label_name=best["name"],
            urgencia=best["urgencia"],
            urgency_probability=urgency_probability,
            probabilities_calibrated=self.probabilities_calibrated,
        )


def _digest(meta_core: dict, arrays: dict[str, np.ndarray]) -> str:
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


def _read_arrays(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as npz:
            return {name: npz[name] for name in npz.files}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise ModelLoadError(f"artefato ausente ou ilegível ({type(exc).__name__})") from None


def _build_classifier(meta: dict, arrays: dict[str, np.ndarray], n_features: int):
    spec = meta["classifier"]
    n_classes = int(spec["n_classes"])
    weights = arrays["clf_w"]
    if weights.shape[-2:] != (n_classes, n_features) or len(meta["classes"]) != n_classes:
        raise ModelLoadError("dimensões do classificador inconsistentes")
    if spec["kind"] == "softmax_linear":
        return _SoftmaxLinear(weights, arrays["clf_b"])
    if spec["kind"] == "calibrated_ovr_linear":
        return _CalibratedOvrLinear(weights, arrays["clf_b"], arrays["cal_a"], arrays["cal_c"])
    raise ModelLoadError(f"tipo de classificador desconhecido: {spec['kind']}")


def _self_check(model: ArtifactModel, golden: list[dict]) -> None:
    if not golden:
        raise ModelLoadError("artefato sem auto-teste")
    for sample in golden:
        if model.clean(sample["text"]) != sample["cleaned"]:
            raise ModelLoadError("auto-teste: limpeza diverge da usada no treino")
        proba = model.predict_proba(sample["text"])
        expected = np.asarray(sample["probabilities"], dtype=np.float64)
        if proba.shape != expected.shape or np.max(np.abs(proba - expected)) > GOLDEN_ATOL:
            raise ModelLoadError("auto-teste: probabilidades divergem do treino")
        if model.predict(sample["text"]).label != sample["label"]:
            raise ModelLoadError("auto-teste: classe prevista diverge do treino")


def load_artifact(path: Path) -> ArtifactModel:
    """Carrega, valida integridade e executa o auto-teste embutido no artefato."""
    arrays = _read_arrays(Path(path))
    try:
        meta = json.loads(bytes(arrays.pop("meta")).decode("ascii"))
        if meta["format_version"] != SUPPORTED_FORMAT_VERSION:
            raise ModelLoadError(f"versão de formato não suportada: {meta['format_version']}")

        meta_core = {k: v for k, v in meta.items() if k not in _HASH_EXCLUDED_KEYS}
        if _digest(meta_core, arrays) != meta["sha256"]:
            raise ModelLoadError("falha de integridade (sha256)")

        vocabulary = json.loads(bytes(arrays["vocabulary"]).decode("utf-8"))
        extractor = _TfidfExtractor(vocabulary, arrays["idf"], meta["vectorizer"])
        classifier = _build_classifier(meta, arrays, len(vocabulary))
        model = ArtifactModel(meta, TextCleaner(meta["cleaning_steps"]), extractor, classifier)
        _self_check(model, meta["golden"])
    except ModelLoadError:
        raise
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, re.error) as exc:
        raise ModelLoadError(f"artefato inválido ({type(exc).__name__})") from None
    return model
