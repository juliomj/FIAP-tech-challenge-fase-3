"""Aplicação FastAPI, rotas e tratamento de erros sem expor laudos."""

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.predictor import Predictor, get_predictor
from app.schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse

logger = logging.getLogger(__name__)


class InferenceError(Exception):
    """Falha controlada, sem texto clínico na exceção HTTP."""


def create_app() -> FastAPI:
    application = FastAPI(
        title="Classificação de urgência de laudos",
        version=__version__,
        description=(
            "Tech Challenge — Fase 3, Etapa 1. A implementação atual retorna uma "
            "classificação constante e provisória; não executa um modelo clínico."
        ),
    )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # O erro padrão inclui `input`, que pode conter o laudo integral.
        issues = [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        error = ErrorResponse(detail="Entrada inválida.", errors=issues)
        return JSONResponse(status_code=422, content=error.model_dump())

    @application.exception_handler(InferenceError)
    async def internal_error(request: Request, exc: InferenceError) -> JSONResponse:
        error = ErrorResponse(detail="Erro interno ao processar a solicitação.")
        return JSONResponse(status_code=500, content=error.model_dump())

    @application.get("/health", response_model=HealthResponse, tags=["infraestrutura"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @application.post(
        "/v1/predict",
        response_model=PredictResponse,
        tags=["inferência"],
        summary="Classificar a urgência de um laudo (resposta provisória)",
        responses={
            422: {"model": ErrorResponse, "description": "Entrada inválida"},
            500: {"model": ErrorResponse, "description": "Falha interna"},
        },
    )
    def predict(
        payload: PredictRequest,
        predictor: Annotated[Predictor, Depends(get_predictor)],
    ) -> PredictResponse:
        # Rota síncrona: o FastAPI a executa fora do event loop.
        try:
            return PredictResponse.model_validate(predictor.predict(payload.texto))
        except Exception as exc:
            # Tratar aqui evita que o servidor registre o traceback com texto clínico.
            logger.error("Falha interna de inferência: %s", type(exc).__name__)
            raise InferenceError from None

    return application


app = create_app()
