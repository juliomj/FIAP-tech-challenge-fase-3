import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def application():
    return create_app()


@pytest.fixture
def client(application):
    with TestClient(application, raise_server_exceptions=False) as test_client:
        yield test_client
