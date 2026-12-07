"""Fixtures com artefatos controlados: modelos sintéticos treinados e exportados em tmp."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@pytest.fixture(scope="session")
def corpus():
    from helpers import make_corpus

    return make_corpus()


@pytest.fixture(scope="session")
def fitted(corpus):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    from model.train_model import ESTIMATORS, build_pipeline

    return {
        family: build_pipeline(make_estimator()).fit(corpus.train_texts, corpus.train_labels)
        for family, make_estimator in ESTIMATORS.items()
    }


@pytest.fixture(scope="session")
def artifacts(fitted, tmp_path_factory):
    from helpers import GOLDEN_TEXTS, LABEL_NAMES

    from model.config import URGENCY_LEVELS, URGENCY_MAP
    from model.export_model import export_artifact

    directory = tmp_path_factory.mktemp("artifacts")
    paths = {}
    for family, pipeline in fitted.items():
        paths[family] = directory / f"{family}.npz"
        export_artifact(
            pipeline,
            LABEL_NAMES,
            URGENCY_MAP,
            URGENCY_LEVELS,
            paths[family],
            family,
            golden_texts=GOLDEN_TEXTS,
        )
    return paths


@pytest.fixture
def model_client(monkeypatch):
    """Fábrica de clientes HTTP com o modelo real carregado de um artefato indicado."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.predictor import get_predictor

    clients = []

    def make(artifact_path, **env):
        monkeypatch.setenv("MODEL_ARTIFACT_PATH", str(artifact_path))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        get_predictor.cache_clear()
        client = TestClient(create_app(), raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    get_predictor.cache_clear()
