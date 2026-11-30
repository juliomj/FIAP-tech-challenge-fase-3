"""Ponto de extensão para o modelo da etapa 2, sem acoplamento ao HTTP."""

from functools import lru_cache
from typing import Protocol

from app.schemas import PredictResponse, Urgencia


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


@lru_cache
def get_predictor() -> Predictor:
    """Substituir a implementação aqui e carregar o modelo uma vez por processo."""
    return PlaceholderPredictor()
