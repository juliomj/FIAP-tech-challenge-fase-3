"""Mede HTTP real com payload sintético; não é a baseline do modelo da etapa 5."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

PAYLOAD = {"texto": "Laudo sintético para medição da infraestrutura inicial da API."}


def percentile(values: list[float], percent: float) -> float:
    """Percentil pelo método nearest-rank, sem interpolação."""
    return sorted(values)[max(0, math.ceil(len(values) * percent / 100) - 1)]


def measure(base_url: str, samples: int, warmup: int, environment: str) -> dict:
    durations = []
    failures = []
    request_bytes = len(json.dumps(PAYLOAD, ensure_ascii=False).encode("utf-8"))
    with httpx.Client(base_url=base_url, timeout=10, trust_env=False) as client:
        client.get("/health").raise_for_status()
        for _ in range(warmup):
            response = client.post("/v1/predict", json=PAYLOAD)
            response.raise_for_status()
            if response.json().get("provisorio") is not True:
                raise RuntimeError("A medição da etapa 1 exige o predictor provisório.")
        request_bytes = len(client.build_request("POST", "/v1/predict", json=PAYLOAD).content)
        for index in range(samples):
            start = time.perf_counter_ns()
            try:
                response = client.post("/v1/predict", json=PAYLOAD)
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                response.raise_for_status()
                result = response.json()
                if (
                    result.get("provisorio") is not True
                    or result.get("versao_modelo") != "placeholder-v1"
                ):
                    raise ValueError("Resposta incompatível com o simulador da etapa 1.")
                durations.append(elapsed)
            except (httpx.HTTPError, ValueError) as exc:
                failures.append({"sample": index + 1, "error_type": type(exc).__name__})
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": "infraestrutura inicial com resposta provisória; não é baseline do modelo",
        "environment": environment,
        "base_url": base_url,
        "endpoint": "/v1/predict",
        "model_version": "placeholder-v1",
        "git_commit": commit,
        "client_platform": platform.platform(),
        "client_processor": platform.processor(),
        "client_logical_cpus": os.cpu_count(),
        "client_python": platform.python_version(),
        "client_httpx": version("httpx"),
        "payload_characters": len(PAYLOAD["texto"]),
        "payload_bytes": request_bytes,
        "samples": samples,
        "warmup_excluded": warmup,
        "concurrency": 1,
        "connection": "HTTP/1.1 keep-alive; sem proxy; uma conexão reutilizada",
        "successful_requests": len(durations),
        "failed_requests": len(failures),
        "failures": failures,
        "percentile_method": "nearest-rank",
        "latency_ms": {
            "min": min(durations),
            "mean": statistics.mean(durations),
            "p50": percentile(durations, 50),
            "p95": percentile(durations, 95),
            "p99": percentile(durations, 99),
            "max": max(durations),
        }
        if durations
        else None,
        "raw_successful_latency_ms": durations,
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
    parser.add_argument("--environment", required=True, help="Descreva host/container e recursos.")
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/latest.json"))
    args = parser.parse_args()
    report = measure(args.base_url, args.samples, args.warmup, args.environment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {key: value for key, value in report.items() if key != "raw_successful_latency_ms"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if report["failed_requests"] else 0


if __name__ == "__main__":
    sys.exit(main())
