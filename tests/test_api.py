import pytest

from app.errors import ModelUnavailableError
from app.predictor import get_predictor
from app.schemas import PredictResponse, Urgencia


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


def test_ready_with_simulator(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "versao_modelo": None}


def test_placeholder_contract(client):
    """O simulador é injetado pela fixture `application`, isolado de qualquer artefato real."""
    response = client.post("/v1/predict", json={"texto": "Laudo sintético de teste."})
    assert response.status_code == 200
    assert response.json() == {
        "classificacao": "normal",
        "provisorio": True,
        "versao_modelo": "placeholder-v1",
        "confianca": None,
        "mensagem": (
            "Resposta provisória para teste de integração. Não utilizar para decisão clínica."
        ),
    }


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
        {"texto": {"laudo": "texto"}},
        {"texto": "a" * 20_001},
        {"texto": "laudo", "paciente": "DADO_SENSIVEL"},
        ["laudo"],
        "laudo",
        None,
    ],
)
def test_invalid_input(client, payload):
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"] == "Entrada inválida."
    assert response.json()["errors"]
    assert "DADO_SENSIVEL" not in response.text
    assert all("input" not in error for error in response.json()["errors"])


def test_invalid_json_does_not_echo_body(client):
    response = client.post(
        "/v1/predict",
        content='{"texto":"DADO_SENSIVEL",',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "DADO_SENSIVEL" not in response.text


def test_missing_body(client):
    assert client.post("/v1/predict").status_code == 422


def test_wrong_content_type(client):
    response = client.post("/v1/predict", content="laudo", headers={"Content-Type": "text/plain"})
    assert response.status_code == 422


@pytest.mark.parametrize("text", ["a", "a" * 20_000, "  ação e atenção: laudo sintético  "])
def test_valid_boundaries(client, text):
    assert client.post("/v1/predict", json={"texto": text}).status_code == 200


@pytest.mark.parametrize("urgencia", list(Urgencia))
def test_model_can_replace_placeholder_without_changing_contract(application, client, urgencia):
    class FakeModel:
        def predict(self, texto):
            assert texto == "laudo sintético"
            return PredictResponse(
                classificacao=urgencia,
                provisorio=False,
                versao_modelo="fake-test-v1",
                confianca=0.9,
                mensagem="Modelo fictício usado apenas no teste de contrato.",
            )

    application.dependency_overrides[get_predictor] = lambda: FakeModel()
    response = client.post("/v1/predict", json={"texto": "  laudo sintético  "})
    assert response.status_code == 200
    assert response.json()["classificacao"] == urgencia.value
    assert response.json()["provisorio"] is False
    assert response.json()["confianca"] == 0.9


def test_unavailable_model_returns_503_without_echo(application, client):
    class UnavailableModel:
        ready = False

        def predict(self, texto):
            raise ModelUnavailableError

    application.dependency_overrides[get_predictor] = lambda: UnavailableModel()
    assert client.get("/ready").status_code == 503
    response = client.post("/v1/predict", json={"texto": "DADO_SENSIVEL"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Serviço temporariamente indisponível.", "errors": []}
    assert "DADO_SENSIVEL" not in response.text
    assert client.get("/health").status_code == 200


def test_model_failure_returns_safe_error(application, client, caplog):
    class BrokenModel:
        def predict(self, texto):
            raise RuntimeError(f"Falha ao processar: {texto}")

    application.dependency_overrides[get_predictor] = lambda: BrokenModel()
    response = client.post("/v1/predict", json={"texto": "DADO_SENSIVEL"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Erro interno ao processar a solicitação.", "errors": []}
    assert "DADO_SENSIVEL" not in response.text
    assert "DADO_SENSIVEL" not in caplog.text


def test_swagger_and_openapi_contract(client):
    assert client.get("/docs").status_code == 200
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["components"]["schemas"]["Urgencia"]["enum"] == ["normal", "atencao", "urgente"]
    assert "/ready" in schema["paths"]
    operation = schema["paths"]["/v1/predict"]["post"]
    assert set(operation["responses"]) == {"200", "422", "500", "503"}
    assert operation["responses"]["422"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ErrorResponse"
    }


def test_invalid_model_output_returns_safe_error(application, client, caplog):
    class InvalidModel:
        def predict(self, texto):
            return {"classificacao": "rotulo_invalido", "mensagem": texto}

    application.dependency_overrides[get_predictor] = lambda: InvalidModel()
    response = client.post("/v1/predict", json={"texto": "DADO_SENSIVEL"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Erro interno ao processar a solicitação.", "errors": []}
    assert "DADO_SENSIVEL" not in response.text
    assert "DADO_SENSIVEL" not in caplog.text
