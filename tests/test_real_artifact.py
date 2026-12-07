"""Sanidade do artefato real treinado; ignorado quando o artefato não existe."""

import os
from pathlib import Path

import pytest

from app.model_artifact import load_artifact
from app.schemas import Urgencia
from model.config import MODEL_FILE, MODELS_DIR, URGENCY_MAP

ARTIFACT = Path(os.environ.get("MODEL_ARTIFACT_PATH", MODELS_DIR / MODEL_FILE))
MIN_ACCURACY = 0.7

pytestmark = pytest.mark.skipif(not ARTIFACT.exists(), reason="artefato real não encontrado")

EXAMPLES = (
    (
        1,
        "Adjuvant chemotherapy improved survival in metastatic colorectal carcinoma; "
        "tumor response and progression-free survival were assessed.",
    ),
    (1, "Radiotherapy and tamoxifen in breast cancer: tumor recurrence and lymph node metastasis."),
    (2, "Helicobacter pylori eradication and healing of duodenal ulcer in chronic gastritis."),
    (2, "Colonoscopy findings and treatment of Crohn's disease and ulcerative colitis."),
    (3, "Seizure frequency in epilepsy patients treated with carbamazepine and valproate."),
    (3, "Cerebral cortex lesions and cognitive decline in Alzheimer's and Parkinson's disease."),
    (4, "Myocardial infarction and coronary artery disease: aspirin and beta blockers, mortality."),
    (4, "Hypertension and left ventricular hypertrophy in patients treated with ACE inhibitors."),
    (5, "Bacterial infection and sepsis in hospitalized patients with fever and inflammation."),
    (5, "Postoperative complications, tissue necrosis and chronic inflammation after surgery."),
)


@pytest.fixture(scope="module")
def model():
    return load_artifact(ARTIFACT)


def test_real_artifact_loads_and_passes_its_self_check(model):
    assert model.version
    assert model.urgency_names <= {urgencia.value for urgencia in Urgencia}


def test_real_artifact_urgency_mapping_matches_project_definition(model):
    for label, expected in URGENCY_MAP.items():
        assert model.predict_urgency_for_label(label) == expected


def test_representative_examples_are_mostly_classified_as_expected(model):
    predictions = [(label, model.predict(text)) for label, text in EXAMPLES]
    assert all(p.urgencia in {u.value for u in Urgencia} for _, p in predictions)
    label_hits = sum(p.label == label for label, p in predictions)
    assert label_hits / len(EXAMPLES) >= MIN_ACCURACY
