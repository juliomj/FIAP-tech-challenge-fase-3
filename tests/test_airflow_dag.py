"""Estrutura da DAG de treinamento; ignorado quando o Airflow não está instalado.

Executado no CI dentro da imagem do Airflow (ver docs/airflow.md):
    python -m pytest tests/test_airflow_dag.py --noconftest -o addopts=""
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("airflow.sdk")

DAG_FILE = (
    Path(__file__).resolve().parents[1]
    / "orchestration"
    / "dags"
    / "treinamento_modelo_urgencia.py"
)
TASKS = (
    "carregar_dados",
    "preparar_dados",
    "treinar_modelo",
    "avaliar_modelo",
    "salvar_artefato",
)


@pytest.fixture(scope="module")
def dag():
    spec = importlib.util.spec_from_file_location("treinamento_modelo_urgencia", DAG_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dag_treinamento


def test_dag_is_manual_and_runs_one_at_a_time(dag):
    assert dag.dag_id == "treinamento_modelo_urgencia"
    assert dag.schedule is None
    assert dag.catchup is False
    assert dag.max_active_runs == 1


def test_dag_has_the_five_training_tasks_in_sequence(dag):
    assert set(dag.task_ids) == set(TASKS)
    for upstream, downstream in zip(TASKS, TASKS[1:], strict=False):
        assert dag.get_task(downstream).upstream_task_ids == {upstream}
    assert dag.get_task(TASKS[0]).upstream_task_ids == set()
    assert dag.get_task(TASKS[-1]).downstream_task_ids == set()


def test_only_the_download_is_retried(dag):
    assert dag.get_task("carregar_dados").retries == 2
    assert all(dag.get_task(task_id).retries == 0 for task_id in TASKS[1:])


def test_quality_threshold_is_a_dag_param(dag):
    assert dag.params["min_urgency_macro_f1"] == pytest.approx(0.70)
