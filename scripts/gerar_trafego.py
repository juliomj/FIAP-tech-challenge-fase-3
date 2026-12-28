"""Gera requisições sintéticas contínuas para visualizar as métricas no Grafana.

A cada 10 requisições, uma é inválida (422). Respostas 5xx dependem do estado da API:
docs/evidencias/etapa-4/README.md mostra como provocá-las.
"""

import argparse
import time
from collections import Counter

import httpx

VALIDA = {"texto": "Randomized trial of chemotherapy in patients with metastatic breast cancer."}
INVALIDA = {"texto": ""}
INTERVALO_SEGUNDOS = 0.05


def gerar(base_url: str, segundos: float) -> Counter:
    respostas = Counter()
    fim = time.monotonic() + segundos
    with httpx.Client(base_url=base_url, timeout=10, trust_env=False) as client:
        while time.monotonic() < fim:
            payload = INVALIDA if respostas.total() % 10 == 9 else VALIDA
            respostas[client.post("/v1/predict", json=payload).status_code] += 1
            time.sleep(INTERVALO_SEGUNDOS)
    return respostas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--segundos", type=float, default=60)
    args = parser.parse_args()
    for status, total in sorted(gerar(args.base_url, args.segundos).items()):
        print(f"status {status}: {total} respostas")
