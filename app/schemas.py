"""Contrato público; preservar estes campos durante a integração do modelo."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Urgencia(StrEnum):
    NORMAL = "normal"
    ATENCAO = "atencao"
    URGENTE = "urgente"


TextoLaudo = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=20_000),
]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texto: TextoLaudo = Field(
        description="Texto do laudo (1 a 20.000 caracteres após remover espaços nas extremidades).",
        examples=["Laudo sintético utilizado exclusivamente para testar a integração."],
    )


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classificacao: Urgencia
    provisorio: bool = Field(
        description="true indica uma resposta simulada, sem inferência clínica."
    )
    versao_modelo: str = Field(min_length=1)
    confianca: float | None = Field(
        ge=0, le=1, description="Probabilidade calibrada, quando disponível; null caso contrário."
    )
    mensagem: str = Field(min_length=1)


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorResponse(BaseModel):
    detail: str
    errors: list[ValidationIssue] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadinessResponse(BaseModel):
    status: str
    versao_modelo: str | None = None
