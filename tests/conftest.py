import pytest
from fastapi.testclient import TestClient
from model_fixtures import artifacts, corpus, fitted, model_client  # noqa: F401

from app.main import create_app
from app.predictor import PlaceholderPredictor, get_predictor


@pytest.fixture
def application():
    """Aplicação com o simulador injetado: os testes de contrato não dependem de artefato."""
    application = create_app()
    application.dependency_overrides[get_predictor] = lambda: PlaceholderPredictor()
    return application


@pytest.fixture
def client(application):
    with TestClient(application, raise_server_exceptions=False) as test_client:
        yield test_client
