"""Integração API + modelo real, com artefatos sintéticos controlados."""

import logging

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from helpers import LABEL_NAMES  # noqa: E402

from app.predictor import ModelPredictor, get_predictor  # noqa: E402
from app.schemas import PredictResponse, Urgencia  # noqa: E402
from model.config import URGENCY_MAP  # noqa: E402

CONTRACT_KEYS = {"classificacao", "provisorio", "versao_modelo", "confianca", "mensagem"}
CONTRACT_CLASSES = {urgencia.value for urgencia in Urgencia}
FAMILIES = ["logistic_regression", "complement_nb", "linear_svc_calibrated"]
SECRET = "DADO_SENSIVEL"


def prototype(label: int) -> str:
    terms = " ".join(f"c{label - 1}term{i}" for i in range(1, 11))
    return f"{terms} common1 common2"


def test_default_predictor_is_the_real_model_not_the_simulator(model_client, artifacts):
    client = model_client(artifacts["logistic_regression"])
    body = client.post("/v1/predict", json={"texto": prototype(1)}).json()
    assert body["provisorio"] is False
    assert body["versao_modelo"] != "placeholder-v1"


@pytest.mark.parametrize("family", FAMILIES)
def test_response_follows_the_contract(family, model_client, artifacts):
    client = model_client(artifacts[family])

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["versao_modelo"].startswith(f"{family}-")

    response = client.post("/v1/predict", json={"texto": prototype(1)})
    body = response.json()
    assert response.status_code == 200
    assert set(body) == CONTRACT_KEYS
    assert PredictResponse.model_validate(body)
    assert body["classificacao"] in CONTRACT_CLASSES
    assert body["provisorio"] is False
    assert body["versao_modelo"] == ready.json()["versao_modelo"]
    assert body["mensagem"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("label", sorted(LABEL_NAMES))
def test_representative_examples_map_to_the_expected_urgency(
    family, label, model_client, artifacts
):
    client = model_client(artifacts[family])
    body = client.post("/v1/predict", json={"texto": prototype(label)}).json()
    assert body["classificacao"] == URGENCY_MAP[label]
    assert LABEL_NAMES[label] in body["mensagem"]


def test_every_returned_class_belongs_to_the_contract(model_client, artifacts, corpus):
    client = model_client(artifacts["logistic_regression"])
    seen = set()
    for text in corpus.test_texts[:80]:
        body = client.post("/v1/predict", json={"texto": text}).json()
        assert body["classificacao"] in CONTRACT_CLASSES
        seen.add(body["classificacao"])
    assert seen == CONTRACT_CLASSES


def test_confidence_is_null_without_calibration(model_client, artifacts):
    client = model_client(artifacts["logistic_regression"])
    assert client.post("/v1/predict", json={"texto": prototype(1)}).json()["confianca"] is None


def test_confidence_is_a_probability_when_calibrated(model_client, artifacts, corpus):
    client = model_client(artifacts["linear_svc_calibrated"])
    for text in corpus.test_texts[:20]:
        confianca = client.post("/v1/predict", json={"texto": text}).json()["confianca"]
        assert 0.0 <= confianca <= 1.0


@pytest.mark.parametrize("text", ["a", "a" * 20_000, "  ação e atenção: laudo sintético  "])
def test_valid_input_without_known_terms_gets_the_cautious_default(text, model_client, artifacts):
    client = model_client(artifacts["logistic_regression"])
    response = client.post("/v1/predict", json={"texto": text})
    assert response.status_code == 200
    body = response.json()
    assert body["classificacao"] == "atencao"
    assert body["provisorio"] is False
    assert body["confianca"] is None
    assert "sem termos reconhecidos" in body["mensagem"]


def test_cautious_default_is_configurable(model_client, artifacts):
    client = model_client(artifacts["logistic_regression"], UNRECOGNIZED_TEXT_URGENCY="urgente")
    body = client.post("/v1/predict", json={"texto": "a"}).json()
    assert body["classificacao"] == "urgente"


def test_invalid_cautious_default_makes_the_model_unavailable(model_client, artifacts):
    client = model_client(artifacts["logistic_regression"], UNRECOGNIZED_TEXT_URGENCY="normal2")
    assert client.get("/ready").status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"texto": ""},
        {"texto": " \n\t "},
        {"texto": None},
        {"texto": 123},
        {"texto": True},
        {"texto": ["laudo"]},
        {"texto": "a" * 20_001},
        {"texto": "laudo", "paciente": SECRET},
    ],
)
def test_invalid_input_is_rejected_before_inference(payload, model_client, artifacts, monkeypatch):
    def must_not_run(self, texto):
        raise AssertionError("o modelo não deve ser chamado com entrada inválida")

    client = model_client(artifacts["logistic_regression"])
    monkeypatch.setattr(ModelPredictor, "predict", must_not_run)
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"] == "Entrada inválida."
    assert SECRET not in response.text


def test_model_is_loaded_once_per_process(model_client, artifacts, corpus, monkeypatch):
    calls = []
    original = ModelPredictor.from_artifact.__func__

    def counting(cls, path):
        calls.append(path)
        return original(cls, path)

    monkeypatch.setattr(ModelPredictor, "from_artifact", classmethod(counting))
    client = model_client(artifacts["logistic_regression"])
    for text in corpus.test_texts[:3]:
        assert client.post("/v1/predict", json={"texto": text}).status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["missing", "corrupted"])
def test_unavailable_model_is_reported_by_readiness(kind, model_client, tmp_path):
    path = tmp_path / "modelo.npz"
    if kind == "corrupted":
        path.write_bytes(b"corrompido")
    client = model_client(path)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503

    response = client.post("/v1/predict", json={"texto": SECRET})
    assert response.status_code == 503
    assert response.json() == {"detail": "Serviço temporariamente indisponível.", "errors": []}
    assert SECRET not in response.text


def test_failed_load_is_not_retried_on_every_request(model_client, tmp_path, monkeypatch):
    calls = []
    original = ModelPredictor.from_artifact.__func__

    def counting(cls, path):
        calls.append(path)
        return original(cls, path)

    monkeypatch.setattr(ModelPredictor, "from_artifact", classmethod(counting))
    client = model_client(tmp_path / "nao_existe.npz")
    for _ in range(3):
        assert client.post("/v1/predict", json={"texto": "laudo"}).status_code == 503
    assert len(calls) == 1


def test_artifact_with_urgency_outside_the_contract_is_unavailable(model_client, fitted, tmp_path):
    from helpers import GOLDEN_TEXTS

    from model.config import URGENCY_LEVELS
    from model.export_model import export_artifact

    mapping = {**URGENCY_MAP, 1: "critico"}
    path = tmp_path / "fora_do_contrato.npz"
    export_artifact(
        fitted["logistic_regression"],
        LABEL_NAMES,
        mapping,
        (*URGENCY_LEVELS, "critico"),
        path,
        "logistic_regression",
        golden_texts=GOLDEN_TEXTS,
    )
    client = model_client(path)
    assert client.get("/ready").status_code == 503
    assert client.post("/v1/predict", json={"texto": prototype(1)}).status_code == 503


def test_inference_errors_do_not_leak_text_to_response_or_logs(model_client, artifacts, caplog):
    client = model_client(artifacts["logistic_regression"])

    class Broken:
        def predict(self, texto):
            raise RuntimeError(texto)

    client.app.dependency_overrides[get_predictor] = lambda: Broken()
    with caplog.at_level(logging.DEBUG):
        response = client.post("/v1/predict", json={"texto": SECRET})
    assert response.status_code == 500
    assert SECRET not in response.text
    assert SECRET not in caplog.text
