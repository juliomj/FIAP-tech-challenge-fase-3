"""Etapas de model/pipeline.py (as mesmas executadas pelas tasks do Airflow).

Usa o corpus sintético de helpers.py gravado no formato dos CSVs brutos do dataset,
então o download é ignorado e nenhum dado externo é necessário.
"""

import json
from functools import partial

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

import pandas as pd  # noqa: E402
from helpers import GOLDEN_TEXTS, LABEL_NAMES, make_corpus  # noqa: E402

from app.model_artifact import load_artifact  # noqa: E402
from model import pipeline  # noqa: E402
from model.config import (  # noqa: E402
    LABEL_COL,
    LABEL_NAME_COL,
    LABELS_FILE,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    REPORT_FILE,
    TEST_FILE,
    TEXT_COL,
    TRAIN_FILE,
)
from model.export_model import export_artifact  # noqa: E402

RUN_ID = "manual__2026-12-18T10:00:00+00:00"


def _write_raw(raw_dir):
    corpus = make_corpus()
    raw_dir.mkdir(parents=True)
    pd.DataFrame({LABEL_COL: corpus.train_labels, TEXT_COL: corpus.train_texts}).to_csv(
        raw_dir / TRAIN_FILE, index=False
    )
    pd.DataFrame({LABEL_COL: corpus.test_labels, TEXT_COL: corpus.test_texts}).to_csv(
        raw_dir / TEST_FILE, index=False
    )
    pd.DataFrame({LABEL_COL: list(LABEL_NAMES), LABEL_NAME_COL: list(LABEL_NAMES.values())}).to_csv(
        raw_dir / LABELS_FILE, index=False
    )
    return corpus


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """Executa as cinco etapas em sequência, em diretórios temporários."""
    base = tmp_path_factory.mktemp("pipeline")
    dirs = {name: base / name for name in ("raw", "processed", "runs", "models", "reports")}
    corpus = _write_raw(dirs["raw"])

    with pytest.MonkeyPatch.context() as mp:
        # O corpus sintético não tem os termos dos textos de auto-teste reais.
        mp.setattr(
            "model.train_model.export_artifact", partial(export_artifact, golden_texts=GOLDEN_TEXTS)
        )
        loaded = pipeline.load_data(dirs["raw"])
        prepared = pipeline.prepare(dirs["raw"], dirs["processed"])
        trained = pipeline.train(RUN_ID, dirs["processed"], dirs["runs"])
        run_files = sorted(p.name for p in pipeline.run_dir_for(RUN_ID, dirs["runs"]).iterdir())
        evaluated = pipeline.evaluate_model(RUN_ID, dirs["processed"], dirs["runs"])
        saved = pipeline.save(
            RUN_ID, dirs["processed"], dirs["runs"], dirs["models"], dirs["reports"]
        )

    return {
        "dirs": dirs,
        "corpus": corpus,
        "loaded": loaded,
        "prepared": prepared,
        "trained": trained,
        "run_files": run_files,
        "evaluated": evaluated,
        "saved": saved,
    }


def test_load_data_validates_existing_raw_files(flow):
    corpus = flow["corpus"]
    assert flow["loaded"]["train_rows"] == len(corpus.train_texts)
    assert flow["loaded"]["test_rows"] == len(corpus.test_texts)
    assert flow["loaded"]["labels"] == len(LABEL_NAMES)


def test_prepare_writes_processed_files(flow):
    processed = flow["dirs"]["processed"]
    assert (processed / "train_clean.csv").exists()
    assert flow["prepared"]["train_rows"] > 0
    assert flow["prepared"]["test_rows"] > 0


def test_train_persists_the_pipeline_between_tasks(flow):
    assert flow["run_files"] == ["cv_table.json", "pipeline.joblib"]
    assert flow["trained"]["model_family"] in {
        "logistic_regression",
        "complement_nb",
        "linear_svc_calibrated",
    }


def test_evaluation_beats_the_baseline(flow):
    summary = flow["evaluated"]
    assert summary["urgency_macro_f1"] > summary["baseline_urgency_macro_f1"]
    assert summary["label_macro_f1"] > summary["baseline_label_macro_f1"]
    json.dumps(summary)  # vira XCom: precisa ser serializável


def test_save_publishes_a_loadable_artifact_and_cleans_the_run(flow):
    models, reports = flow["dirs"]["models"], flow["dirs"]["reports"]
    saved = flow["saved"]

    model = load_artifact(models / MODEL_FILE)
    assert model.version == saved["model_version"]
    assert saved["previous_model_version"] is None
    assert saved["version_changed"] is True

    metadata = json.loads((models / MODEL_METADATA_FILE).read_text("utf-8"))
    assert metadata["training_run_id"] == RUN_ID
    assert metadata["trained_at"] == saved["trained_at"]
    assert metadata["artifact_verification"]["texts_compared"] > 0
    assert (reports / METRICS_FILE).exists()
    assert (reports / REPORT_FILE).exists()
    assert not pipeline.run_dir_for(RUN_ID, flow["dirs"]["runs"]).exists()
    json.dumps(saved)


def test_current_version_reads_existing_metadata(flow, tmp_path):
    assert pipeline._current_version(flow["dirs"]["models"]) == flow["saved"]["model_version"]
    assert pipeline._current_version(tmp_path) is None


def test_steps_fail_when_previous_outputs_are_missing(flow, tmp_path):
    processed = flow["dirs"]["processed"]
    with pytest.raises(FileNotFoundError):
        pipeline.evaluate_model("sem-treino", processed, tmp_path)
    with pytest.raises(FileNotFoundError):
        pipeline.save("sem-avaliacao", processed, tmp_path, tmp_path / "m", tmp_path / "r")
    with pytest.raises(FileNotFoundError):
        pipeline.train("sem-dados", tmp_path / "vazio", tmp_path)


GOOD = {
    "label_macro_f1": 0.7,
    "urgency_macro_f1": 0.75,
    "baseline_label_macro_f1": 0.1,
    "baseline_urgency_macro_f1": 0.15,
}


def test_quality_gate_accepts_a_model_above_baseline_and_minimum():
    pipeline.check_quality(GOOD, min_urgency_macro_f1=0.7)


@pytest.mark.parametrize(
    ("changes", "minimum", "message"),
    [
        ({"label_macro_f1": 0.1}, 0.0, "condition_label"),
        ({"urgency_macro_f1": 0.15}, 0.0, "urgência não supera"),
        ({}, 0.8, "abaixo do mínimo"),
    ],
)
def test_quality_gate_rejects_weak_models(changes, minimum, message):
    with pytest.raises(pipeline.QualityGateError, match=message):
        pipeline.check_quality({**GOOD, **changes}, min_urgency_macro_f1=minimum)


@pytest.mark.parametrize(
    ("run_id", "expected"),
    [
        ("manual__2026-12-18T10:00:00+00:00", "manual__2026-12-18T10_00_00_00_00"),
        ("local", "local"),
        ("a/../b", "a_.._b"),
    ],
)
def test_run_dir_is_a_safe_child_of_runs_dir(tmp_path, run_id, expected):
    assert pipeline.run_dir_for(run_id, tmp_path) == tmp_path / expected


@pytest.mark.parametrize("run_id", ["", "../..", "///"])
def test_run_dir_rejects_ids_without_a_safe_name(tmp_path, run_id):
    with pytest.raises(ValueError):
        pipeline.run_dir_for(run_id, tmp_path)


def test_cli_runs_a_single_step(monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "train", lambda run_id: {"run_id": run_id})
    assert pipeline.main(["treinar", "--run-id", "cli"]) == {"run_id": "cli"}
    assert json.loads(capsys.readouterr().out) == {"run_id": "cli"}
