"""Mede o caminho HTTP completo da API com o modelo real, com payloads sintéticos.

Cada cenário usa um texto de tamanho diferente e valida que a resposta veio da
inferência do modelo (e não do simulador nem do caminho de texto sem termos
conhecidos). Não avalia a qualidade clínica nem a acurácia do modelo.
"""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

SENTENCE = (
    "Randomized trial of chemotherapy in patients with metastatic breast cancer; "
    "tumor response and survival were assessed after treatment. "
)
SCENARIOS = {"curto": 120, "tipico": 1_500, "limite": 20_000}
URGENCIAS = {"normal", "atencao", "urgente"}
CONTRACT_KEYS = {"classificacao", "provisorio", "versao_modelo", "confianca", "mensagem"}
NO_TERMS_MARKER = "sem termos reconhecidos"


def make_text(characters: int) -> str:
    text = (SENTENCE * (characters // len(SENTENCE) + 1))[:characters]
    return text[:-1] + "." if text.endswith(" ") else text


def percentile(values: list[float], percent: float) -> float:
    """Percentil pelo método nearest-rank, sem interpolação."""
    return sorted(values)[max(0, math.ceil(len(values) * percent / 100) - 1)]


def validate(result: dict, model_version: str) -> None:
    if set(result) != CONTRACT_KEYS:
        raise ValueError("campos fora do contrato")
    if result["provisorio"] is not False or result["versao_modelo"] != model_version:
        raise ValueError("resposta não é do modelo real esperado")
    if result["classificacao"] not in URGENCIAS:
        raise ValueError("classe fora do contrato")
    if NO_TERMS_MARKER in result["mensagem"]:
        raise ValueError("o payload não exercitou a inferência do modelo")


def run_requests(base_url: str, payload: dict, count: int, model_version: str) -> dict:
    durations, failures, classes = [], [], Counter()
    with httpx.Client(base_url=base_url, timeout=10, trust_env=False) as client:
        for index in range(count):
            start = time.perf_counter_ns()
            try:
                response = client.post("/v1/predict", json=payload)
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                response.raise_for_status()
                result = response.json()
                validate(result, model_version)
                durations.append(elapsed)
                classes[result["classificacao"]] += 1
            except (httpx.HTTPError, ValueError) as exc:
                failures.append({"sample": index + 1, "error_type": type(exc).__name__})
    return {"durations": durations, "failures": failures, "classes": classes}


def summarize(durations: list[float]) -> dict | None:
    if not durations:
        return None
    return {
        "min": min(durations),
        "mean": statistics.mean(durations),
        "p50": percentile(durations, 50),
        "p95": percentile(durations, 95),
        "p99": percentile(durations, 99),
        "max": max(durations),
    }


def measure_scenario(
    base_url: str, characters: int, samples: int, warmup: int, concurrency: int, version_: str
) -> dict:
    payload = {"texto": make_text(characters)}
    with httpx.Client(base_url=base_url, timeout=10, trust_env=False) as client:
        request_bytes = len(client.build_request("POST", "/v1/predict", json=payload).content)

    warm = run_requests(base_url, payload, warmup, version_)
    if warm["failures"]:
        raise RuntimeError(f"aquecimento falhou: {warm['failures'][0]['error_type']}")

    shares = [samples // concurrency + (i < samples % concurrency) for i in range(concurrency)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        runs = list(pool.map(lambda n: run_requests(base_url, payload, n, version_), shares))
    wall_seconds = time.perf_counter() - start

    durations = [d for run in runs for d in run["durations"]]
    failures = [f for run in runs for f in run["failures"]]
    classes = sum((run["classes"] for run in runs), Counter())
    return {
        "payload_characters": len(payload["texto"]),
        "payload_bytes": request_bytes,
        "successful_requests": len(durations),
        "failed_requests": len(failures),
        "failures": failures,
        "classifications": dict(classes),
        "wall_seconds": wall_seconds,
        "throughput_rps": len(durations) / wall_seconds if wall_seconds else None,
        "latency_ms": summarize(durations),
        "raw_successful_latency_ms": durations,
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def measure(args: argparse.Namespace) -> dict:
    with httpx.Client(base_url=args.base_url, timeout=10, trust_env=False) as client:
        client.get("/health").raise_for_status()
        ready = client.get("/ready")
        ready.raise_for_status()
        model_version = ready.json()["versao_modelo"]

    scenarios = {
        name: measure_scenario(
            args.base_url, characters, args.samples, args.warmup, args.concurrency, model_version
        )
        for name, characters in SCENARIOS.items()
    }
    artifact = args.artifact if args.artifact.exists() else None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": "latência HTTP da API com o modelo real; payload sintético; não avalia qualidade",
        "environment": args.environment,
        "base_url": args.base_url,
        "endpoint": "/v1/predict",
        "model_version": model_version,
        "artifact_bytes": artifact.stat().st_size if artifact else None,
        "git_commit": git_commit(),
        "client_platform": platform.platform(),
        "client_processor": platform.processor(),
        "client_logical_cpus": os.cpu_count(),
        "client_python": platform.python_version(),
        "client_httpx": version("httpx"),
        "samples_per_scenario": args.samples,
        "warmup_excluded": args.warmup,
        "concurrency": args.concurrency,
        "connection": "HTTP/1.1 keep-alive; sem proxy; uma conexão por thread",
        "percentile_method": "nearest-rank",
        "scenarios": scenarios,
    }


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("O valor deve ser maior ou igual a 1.")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--samples", type=positive, default=200)
    parser.add_argument("--warmup", type=positive, default=20)
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument("--artifact", type=Path, default=Path("models/urgency_model.npz"))
    parser.add_argument("--environment", required=True, help="Descreva host/container e recursos.")
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/latest.json"))
    args = parser.parse_args()

    report = measure(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary = {k: v for k, v in report.items() if k != "scenarios"}
    summary["scenarios"] = {
        name: {k: v for k, v in data.items() if k != "raw_successful_latency_ms"}
        for name, data in report["scenarios"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    failed = sum(data["failed_requests"] for data in report["scenarios"].values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
