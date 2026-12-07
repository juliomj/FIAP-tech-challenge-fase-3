"""Predictors: modelo real (artefato) e simulador, sem acoplamento ao HTTP."""

import logging
from functools import lru_cache
from typing import Protocol

from app import settings
from app.errors import ModelLoadError, ModelUnavailableError, UnclassifiableTextError
from app.model_artifact import ArtifactModel, load_artifact
from app.schemas import PredictResponse, Urgencia

logger = logging.getLogger(__name__)

_URGENCIA_POR_NOME = {urgencia.value: urgencia for urgencia in Urgencia}


class Predictor(Protocol):
    def predict(self, texto: str) -> PredictResponse:
        """Receber texto validado e retornar o contrato público de inferência."""
        ...


class PlaceholderPredictor:
    """Resposta constante: não aplica regras clínicas nem examina o texto."""

    def predict(self, texto: str) -> PredictResponse:
        return PredictResponse(
            classificacao=Urgencia.NORMAL,
            provisorio=True,
            versao_modelo="placeholder-v1",
            confianca=None,
            mensagem=(
                "Resposta provisória para teste de integração. Não utilizar para decisão clínica."
            ),
        )


class ModelPredictor:
    """Classifica a urgência com o modelo carregado do artefato.

    Texto sem nenhum termo reconhecido pelo modelo não tem como ser analisado:
    a resposta é a urgência de cautela configurada (padrão `atencao`), sem
    confiança e com mensagem explícita. Nunca é um `normal` por omissão.
    """

    ready = True

    def __init__(self, model: ArtifactModel):
        unknown = model.urgency_names - set(_URGENCIA_POR_NOME)
        if unknown:
            raise ModelLoadError(f"urgências fora do contrato: {sorted(unknown)}")
        fallback = settings.unrecognized_text_urgency()
        if fallback not in _URGENCIA_POR_NOME:
            raise ModelLoadError("urgência de cautela inválida")
        self._model = model
        self._fallback = _URGENCIA_POR_NOME[fallback]

    @classmethod
    def from_artifact(cls, path) -> "ModelPredictor":
        return cls(load_artifact(path))

    @property
    def versao_modelo(self) -> str:
        return self._model.version

    def predict(self, texto: str) -> PredictResponse:
        try:
            prediction = self._model.predict(texto)
        except UnclassifiableTextError:
            return PredictResponse(
                classificacao=self._fallback,
                provisorio=False,
                versao_modelo=self._model.version,
                confianca=None,
                mensagem=(
                    "Texto sem termos reconhecidos pelo modelo; classificação de cautela "
                    "padrão, sem análise do conteúdo. Não utilizar para decisão clínica."
                ),
            )

        confianca = None
        if prediction.probabilities_calibrated:
            confianca = min(max(prediction.urgency_probability, 0.0), 1.0)
        return PredictResponse(
            classificacao=_URGENCIA_POR_NOME[prediction.urgencia],
            provisorio=False,
            versao_modelo=self._model.version,
            confianca=confianca,
            mensagem=(
                f"Categoria prevista: {prediction.label_name}; a urgência é derivada "
                "dessa categoria por regra do projeto. Modelo experimental; "
                "não utilizar para decisão clínica."
            ),
        )


class UnavailablePredictor:
    """Substitui o modelo quando o carregamento falha, sem recarregar a cada chamada."""

    ready = False
    versao_modelo = None

    def predict(self, texto: str) -> PredictResponse:
        raise ModelUnavailableError


def is_ready(predictor: Predictor) -> bool:
    return bool(getattr(predictor, "ready", True))


@lru_cache
def get_predictor() -> Predictor:
    """Carrega o modelo uma vez por processo; falhas viram `UnavailablePredictor`."""
    path = settings.model_artifact_path()
    try:
        return ModelPredictor.from_artifact(path)
    except Exception as exc:  # noqa: BLE001 - a aplicação deve subir e reportar não-pronta
        logger.error("Falha ao carregar o modelo de %s: %s: %s", path, type(exc).__name__, exc)
        return UnavailablePredictor()
