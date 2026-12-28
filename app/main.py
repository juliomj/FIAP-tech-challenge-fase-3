"""Aplicação FastAPI, rotas e tratamento de erros sem expor laudos."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__
from app.errors import ModelUnavailableError
from app.metrics import medir_requisicao
from app.predictor import Predictor, get_predictor, is_ready
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadinessResponse,
)

logger = logging.getLogger(__name__)


class InferenceError(Exception):
    """Falha controlada, sem texto clínico na exceção HTTP."""


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    # Antecipa o carregamento do modelo: o cache de get_predictor é preenchido aqui.
    provider = application.dependency_overrides.get(get_predictor, get_predictor)
    predictor = provider()

    if is_ready(predictor):
        logger.info(
            "Modelo carregado: %s",
            getattr(predictor, "versao_modelo", "desconhecida"),
        )
    else:
        logger.error("Modelo indisponível; /ready responderá 503.")

    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="Classificação de urgência de laudos",
        version=__version__,
        description=(
            "Tech Challenge — Fase 3. Classifica a urgência (normal, atencao, urgente) de um "
            "texto com um modelo estatístico experimental (TF-IDF + classificador linear); "
            "não é um dispositivo clínico."
        ),
        lifespan=lifespan,
    )
    application.middleware("http")(medir_requisicao)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # O erro padrão inclui `input`, que pode conter o laudo integral.
        issues = [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        error = ErrorResponse(detail="Entrada inválida.", errors=issues)
        return JSONResponse(status_code=422, content=error.model_dump())

    @application.exception_handler(ModelUnavailableError)
    async def unavailable(request: Request, exc: ModelUnavailableError) -> JSONResponse:
        error = ErrorResponse(detail="Serviço temporariamente indisponível.")
        return JSONResponse(status_code=503, content=error.model_dump())

    @application.exception_handler(InferenceError)
    async def internal_error(request: Request, exc: InferenceError) -> JSONResponse:
        error = ErrorResponse(detail="Erro interno ao processar a solicitação.")
        return JSONResponse(status_code=500, content=error.model_dump())

    @application.get("/health", response_model=HealthResponse, tags=["infraestrutura"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        tags=["infraestrutura"],
        summary="Verificar se o modelo está carregado e pronto para inferir",
        responses={503: {"model": ReadinessResponse, "description": "Modelo indisponível"}},
    )
    def ready(predictor: Annotated[Predictor, Depends(get_predictor)]) -> JSONResponse:
        if not is_ready(predictor):
            body = ReadinessResponse(status="unavailable")
            return JSONResponse(status_code=503, content=body.model_dump())
        body = ReadinessResponse(
            status="ready", versao_modelo=getattr(predictor, "versao_modelo", None)
        )
        return JSONResponse(status_code=200, content=body.model_dump())

    @application.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @application.post(
        "/v1/predict",
        response_model=PredictResponse,
        tags=["inferência"],
        summary="Classificar a urgência de um laudo",
        responses={
            422: {"model": ErrorResponse, "description": "Entrada inválida"},
            500: {"model": ErrorResponse, "description": "Falha interna"},
            503: {"model": ErrorResponse, "description": "Modelo indisponível"},
        },
    )
    def predict(
        payload: PredictRequest,
        predictor: Annotated[Predictor, Depends(get_predictor)],
    ) -> PredictResponse:
        # Rota síncrona: o FastAPI a executa fora do event loop.
        try:
            return PredictResponse.model_validate(predictor.predict(payload.texto))
        except ModelUnavailableError:
            raise
        except Exception as exc:
            # Tratar aqui evita que o servidor registre o traceback com texto clínico.
            logger.error("Falha interna de inferência: %s", type(exc).__name__)
            raise InferenceError from None

    return application


app = create_app()
