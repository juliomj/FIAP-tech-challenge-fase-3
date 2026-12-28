"""Métricas Prometheus das requisições HTTP; nenhum label recebe texto do usuário."""

import time

from fastapi import Request, Response
from prometheus_client import Counter, Histogram
from starlette.middleware.base import RequestResponseEndpoint

LABELS = ("metodo", "rota", "status")
METODOS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
OUTRO_METODO = "OUTRO"
ROTA_NAO_MAPEADA = "nao_mapeada"

# Definidos a partir da latência medida (docs/monitoramento.md): mais densos entre 1 e 100 ms.
# fmt: off
BUCKETS_SEGUNDOS = (
    0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03,
    0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0,
)
# fmt: on

requisicoes = Counter("requisicoes_total", "Requisições recebidas pela API.", LABELS)
erros = Counter("erros_total", "Requisições respondidas com status 5xx.", LABELS)
# Começar em 0 permite ao Prometheus detectar o primeiro erro após cada reinício.
for _status in ("500", "503"):
    erros.labels("POST", "/v1/predict", _status)
duracao = Histogram(
    "requisicao_duracao_segundos",
    "Tempo de resposta das requisições, em segundos.",
    LABELS,
    buckets=BUCKETS_SEGUNDOS,
)


async def medir_requisicao(request: Request, call_next: RequestResponseEndpoint) -> Response:
    inicio = time.perf_counter()
    status = 500  # Vale para exceções não tratadas, que não chegam a gerar resposta aqui.
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        _registrar(request, status, time.perf_counter() - inicio)


def _registrar(request: Request, status: int, segundos: float) -> None:
    # Método e caminho são controlados pelo cliente: só valores conhecidos viram label.
    metodo = request.method if request.method in METODOS else OUTRO_METODO
    rota = getattr(request.scope.get("route"), "path", ROTA_NAO_MAPEADA)
    labels = (metodo, rota, str(status))

    requisicoes.labels(*labels).inc()
    duracao.labels(*labels).observe(segundos)
    if status >= 500:
        erros.labels(*labels).inc()
