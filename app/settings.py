"""Configuração por variáveis de ambiente."""

import os
from pathlib import Path

DEFAULT_MODEL_ARTIFACT = "models/urgency_model.npz"


def model_artifact_path() -> Path:
    return Path(os.environ.get("MODEL_ARTIFACT_PATH", DEFAULT_MODEL_ARTIFACT))


DEFAULT_UNRECOGNIZED_TEXT_URGENCY = "atencao"


def unrecognized_text_urgency() -> str:
    """Urgência devolvida quando o texto não tem nenhum termo conhecido pelo modelo."""
    return os.environ.get("UNRECOGNIZED_TEXT_URGENCY", DEFAULT_UNRECOGNIZED_TEXT_URGENCY)
