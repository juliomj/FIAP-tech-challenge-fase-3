"""Verifica uma API em execução, inclusive a imagem Docker no CI."""

import argparse
import time

import httpx


def check(base_url: str) -> None:
    with httpx.Client(base_url=base_url, timeout=3, trust_env=False) as client:
        for attempt in range(30):
            try:
                health = client.get("/health")
                health.raise_for_status()
                assert health.json()["status"] == "ok"
                break
            except (httpx.HTTPError, AssertionError):
                if attempt == 29:
                    raise
                time.sleep(1)
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json")
        schema.raise_for_status()
        assert schema.json()["components"]["schemas"]["Urgencia"]["enum"] == [
            "normal",
            "atencao",
            "urgente",
        ]
        response = client.post("/v1/predict", json={"texto": "Laudo sintético de teste."})
        response.raise_for_status()
        result = response.json()
        assert result["classificacao"] == "normal"
        assert result["provisorio"] is True
        assert result["versao_modelo"] == "placeholder-v1"
        assert result["confianca"] is None
        invalid = client.post("/v1/predict", json={"texto": " "})
        assert invalid.status_code == 422
        assert invalid.json()["detail"] == "Entrada inválida."
    print("Smoke test OK: health, Swagger, OpenAPI, inferência provisória e validação.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    check(parser.parse_args().base_url)
