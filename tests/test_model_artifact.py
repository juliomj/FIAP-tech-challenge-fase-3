import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from helpers import CLEANING_CASES, GOLDEN_TEXTS, LABEL_NAMES  # noqa: E402

import model.export_model as export_model  # noqa: E402
from app.errors import ModelLoadError, UnclassifiableTextError  # noqa: E402
from app.model_artifact import load_artifact  # noqa: E402
from model.config import URGENCY_LEVELS  # noqa: E402
from model.prepare_data import clean_text  # noqa: E402
from model.train_model import ESTIMATORS  # noqa: E402

FAMILIES = list(ESTIMATORS)


@pytest.mark.parametrize("family", FAMILIES)
def test_artifact_matches_sklearn_pipeline(family, fitted, artifacts, corpus):
    model = load_artifact(artifacts[family])
    for text in corpus.test_texts[:100]:
        expected = fitted[family].predict_proba([text])[0]
        np.testing.assert_allclose(model.predict_proba(text), expected, atol=1e-9)
        assert model.predict(text).label == int(fitted[family].predict([text])[0])


@pytest.mark.parametrize("family", FAMILIES)
def test_inference_cleaning_matches_training_cleaning(family, artifacts):
    model = load_artifact(artifacts[family])
    for text in CLEANING_CASES:
        assert model.clean(text) == clean_text(text)


def test_export_is_deterministic(fitted, tmp_path):
    kwargs = dict(
        label_names=LABEL_NAMES,
        urgency_map={1: "urgente", 2: "atencao", 3: "atencao", 4: "urgente", 5: "normal"},
        urgency_levels=URGENCY_LEVELS,
        family="logistic_regression",
        golden_texts=GOLDEN_TEXTS,
    )
    export_model.export_artifact(fitted["logistic_regression"], path=tmp_path / "a.npz", **kwargs)
    export_model.export_artifact(fitted["logistic_regression"], path=tmp_path / "b.npz", **kwargs)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()


def test_version_is_derived_from_content(artifacts):
    versions = {family: load_artifact(path).version for family, path in artifacts.items()}
    assert all(v.startswith(f"{family}-") for family, v in versions.items())
    assert len(set(versions.values())) == len(versions)


def test_urgency_follows_explicit_mapping_not_label_order(fitted, corpus, tmp_path):
    mapping = {1: "normal", 2: "urgente", 3: "atencao", 4: "normal", 5: "atencao"}
    path = tmp_path / "custom.npz"
    export_model.export_artifact(
        fitted["logistic_regression"],
        LABEL_NAMES,
        mapping,
        URGENCY_LEVELS,
        path,
        "logistic_regression",
        golden_texts=GOLDEN_TEXTS,
    )
    model = load_artifact(path)
    seen = set()
    for text in corpus.test_texts[:150]:
        prediction = model.predict(text)
        assert prediction.urgencia == mapping[prediction.label]
        seen.add(prediction.label)
    assert seen == set(mapping)


def test_probabilities_calibrated_flag(artifacts, corpus):
    calibrated = load_artifact(artifacts["linear_svc_calibrated"]).predict(corpus.test_texts[0])
    assert calibrated.probabilities_calibrated
    assert 0.0 <= calibrated.urgency_probability <= 1.0 + 1e-9
    assert (
        not load_artifact(artifacts["logistic_regression"])
        .predict(corpus.test_texts[0])
        .probabilities_calibrated
    )


def test_missing_file_is_a_load_error(tmp_path):
    with pytest.raises(ModelLoadError):
        load_artifact(tmp_path / "nao_existe.npz")


def test_garbage_file_is_a_load_error(tmp_path):
    path = tmp_path / "lixo.npz"
    path.write_bytes(b"isto nao e um artefato")
    with pytest.raises(ModelLoadError):
        load_artifact(path)


def test_tampered_artifact_is_rejected(artifacts, tmp_path):
    arrays = dict(np.load(artifacts["logistic_regression"], allow_pickle=False))
    arrays["idf"] = arrays["idf"] * 1.01
    path = tmp_path / "adulterado.npz"
    np.savez(path, **arrays)
    with pytest.raises(ModelLoadError, match="integridade"):
        load_artifact(path)


def test_unsupported_format_version_is_rejected(artifacts, tmp_path):
    arrays = dict(np.load(artifacts["logistic_regression"], allow_pickle=False))
    meta = json.loads(bytes(arrays["meta"]).decode("ascii"))
    meta["format_version"] = 99
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("ascii"), dtype=np.uint8)
    path = tmp_path / "versao.npz"
    np.savez(path, **arrays)
    with pytest.raises(ModelLoadError, match="formato"):
        load_artifact(path)


def test_self_check_detects_preprocessing_mismatch(fitted, tmp_path, monkeypatch):
    monkeypatch.setattr(export_model, "clean_text", lambda text: text.upper())
    path = tmp_path / "divergente.npz"
    export_model.export_artifact(
        fitted["logistic_regression"],
        LABEL_NAMES,
        {1: "urgente", 2: "atencao", 3: "atencao", 4: "urgente", 5: "normal"},
        URGENCY_LEVELS,
        path,
        "logistic_regression",
        golden_texts=GOLDEN_TEXTS,
    )
    with pytest.raises(ModelLoadError, match="auto-teste"):
        load_artifact(path)


def test_export_rejects_urgency_outside_declared_levels(fitted, tmp_path):
    with pytest.raises(ValueError, match="urgência"):
        export_model.export_artifact(
            fitted["logistic_regression"],
            LABEL_NAMES,
            {1: "critico", 2: "atencao", 3: "atencao", 4: "urgente", 5: "normal"},
            URGENCY_LEVELS,
            tmp_path / "x.npz",
            "logistic_regression",
            golden_texts=GOLDEN_TEXTS,
        )


@pytest.mark.parametrize("value", [None, 123, b"c0term1", ["c0term1"]])
def test_non_string_input_is_rejected(value, artifacts):
    model = load_artifact(artifacts["logistic_regression"])
    with pytest.raises(TypeError):
        model.predict(value)


@pytest.mark.parametrize("text", ["", "   ", "a", "zzzz qqqq", "the and of to", "1234 5678 !!!"])
def test_text_without_known_terms_is_unclassifiable(text, artifacts):
    model = load_artifact(artifacts["logistic_regression"])
    with pytest.raises(UnclassifiableTextError):
        model.predict(text)


@pytest.mark.parametrize("family", FAMILIES)
def test_class_prototypes_are_classified_as_their_class(family, artifacts):
    from model.config import URGENCY_MAP

    model = load_artifact(artifacts[family])
    for label in LABEL_NAMES:
        terms = " ".join(f"c{label - 1}term{i}" for i in range(1, 11))
        prediction = model.predict(f"{terms} common1 common2")
        assert prediction.label == label
        assert prediction.label_name == LABEL_NAMES[label]
        assert prediction.urgencia == URGENCY_MAP[label]


def test_maximum_length_input(artifacts, corpus):
    model = load_artifact(artifacts["logistic_regression"])
    text = " ".join(corpus.test_texts)[:20_000]
    assert len(text) == 20_000
    assert model.predict(text).label in LABEL_NAMES


def test_negation_is_not_modelled(artifacts):
    """Limitação conhecida: 'no'/'not' são stop words, então a negação é ignorada."""
    model = load_artifact(artifacts["logistic_regression"])
    plain = "c1term1 c1term2 c1term3 common4 c1term5"
    negated = "c1term1 c1term2 c1term3 no common4 not c1term5"
    np.testing.assert_allclose(model.predict_proba(plain), model.predict_proba(negated))


@pytest.mark.parametrize("family", FAMILIES)
def test_concurrent_inference_is_consistent(family, artifacts, corpus):
    model = load_artifact(artifacts[family])
    texts = corpus.test_texts[:120]
    serial = [model.predict_proba(t) for t in texts]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(model.predict_proba, texts * 5))
    for i, proba in enumerate(parallel):
        np.testing.assert_array_equal(proba, serial[i % len(texts)])
