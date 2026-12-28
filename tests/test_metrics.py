"""Métricas Prometheus da API (fatia 1 da etapa 4; IDs em docs/etapa4-progresso.md)."""

import subprocess
import sys

import pytest
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from app.errors import ModelUnavailableError
from app.predictor import get_predictor

PREDICT = "/v1/predict"
SECRET = "DADO_SENSIVEL"


def sample(name: str, metodo: str, rota: str, status: str) -> float:
    labels = {"metodo": metodo, "rota": rota, "status": status}
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def delta():
    """Diferença desde a primeira leitura: o registro de métricas é global ao processo."""
    initial = {}

    def read(name, metodo="POST", rota=PREDICT, status="200"):
        key = (name, metodo, rota, status)
        current = sample(*key)
        return current - initial.setdefault(key, current)

    return read


def use_predictor(application, error: Exception) -> None:
    class FailingModel:
        def predict(self, texto):
            raise error

    application.dependency_overrides[get_predictor] = lambda: FailingModel()


def test_met_01_metrics_endpoint_uses_the_prometheus_format(client):
    client.post(PREDICT, json={"texto": "Laudo sintético."})
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=")
    types = {family.name: family.type for family in text_string_to_metric_families(response.text)}
    assert types["requisicoes"] == "counter"
    assert types["erros"] == "counter"
    assert types["requisicao_duracao_segundos"] == "histogram"


def test_met_02_each_request_increments_the_counter(client, delta):
    delta("requisicoes_total")
    for _ in range(2):
        client.post(PREDICT, json={"texto": "Laudo sintético."})
    assert delta("requisicoes_total") == 2


def test_met_03_each_request_records_its_duration(client, delta):
    delta("requisicao_duracao_segundos_count")
    delta("requisicao_duracao_segundos_sum")
    client.post(PREDICT, json={"texto": "Laudo sintético."})
    assert delta("requisicao_duracao_segundos_count") == 1
    assert 0 < delta("requisicao_duracao_segundos_sum") < 5


@pytest.mark.parametrize(
    ("error", "status"), [(RuntimeError(SECRET), "500"), (ModelUnavailableError(), "503")]
)
def test_met_04_server_errors_increment_the_error_counter(
    application, client, delta, error, status
):
    use_predictor(application, error)
    delta("erros_total", status=status)
    delta("requisicoes_total", status=status)
    assert client.post(PREDICT, json={"texto": SECRET}).status_code == int(status)
    assert delta("erros_total", status=status) == 1
    assert delta("requisicoes_total", status=status) == 1


def test_met_04_unhandled_exception_counts_as_500(application, client, delta):
    @application.get("/falha-de-teste")
    def fail():
        raise RuntimeError

    delta("erros_total", "GET", "/falha-de-teste", "500")
    assert client.get("/falha-de-teste").status_code == 500
    assert delta("erros_total", "GET", "/falha-de-teste", "500") == 1


def test_met_04_prediction_errors_start_at_zero():
    """Sem a amostra 0, o Prometheus não detecta o primeiro erro após cada reinício."""
    code = "import app.main; print(app.main.generate_latest().decode())"
    # Processo novo: o registro global já pode ter erros de outros testes.
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    for status in ("500", "503"):
        assert f'erros_total{{metodo="POST",rota="{PREDICT}",status="{status}"}} 0.0' in output


def test_met_05_client_errors_are_counted_apart_from_errors(client, delta):
    delta("erros_total", status="422")
    delta("requisicoes_total", status="422")
    assert client.post(PREDICT, json={"texto": ""}).status_code == 422
    assert delta("requisicoes_total", status="422") == 1
    assert delta("erros_total", status="422") == 0


def test_met_06_labels_never_contain_user_input(client, delta):
    delta("requisicoes_total", "GET", "nao_mapeada", "404")
    delta("requisicoes_total", "OUTRO", PREDICT, "405")

    client.post(f"{PREDICT}?texto={SECRET}", json={"texto": SECRET})
    client.get(f"/{SECRET}/123")
    client.request(SECRET, PREDICT)

    assert delta("requisicoes_total", "GET", "nao_mapeada", "404") == 1
    assert delta("requisicoes_total", "OUTRO", PREDICT, "405") == 1
    assert SECRET not in client.get("/metrics").text
