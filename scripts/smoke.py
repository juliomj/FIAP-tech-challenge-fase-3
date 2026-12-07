"""Verifica uma API em execução, inclusive a imagem Docker no CI.

O artefato do modelo precisa estar disponível para a aplicação (variável
MODEL_ARTIFACT_PATH ou models/urgency_model.npz); caso contrário /ready responde 503.
"""

import argparse
import time

import httpx

URGENCIAS = ["normal", "atencao", "urgente"]
CHAVES = {"classificacao", "provisorio", "versao_modelo", "confianca", "mensagem"}
EXEMPLO = "Adjuvant chemotherapy in patients with metastatic breast cancer: tumor response."


def wait_until(client: httpx.Client, path: str, attempts: int = 30) -> None:
    for attempt in range(attempts):
        try:
            response = client.get(path)
            response.raise_for_status()
            return
        except httpx.HTTPError:
            if attempt == attempts - 1:
                raise
            time.sleep(1)


def check(base_url: str) -> None:
    with httpx.Client(base_url=base_url, timeout=3, trust_env=False) as client:
        wait_until(client, "/health")
        assert client.get("/health").json()["status"] == "ok"
        wait_until(client, "/ready")
        ready = client.get("/ready").json()
        assert ready["status"] == "ready" and ready["versao_modelo"]

        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json")
        schema.raise_for_status()
        assert schema.json()["components"]["schemas"]["Urgencia"]["enum"] == URGENCIAS

        response = client.post("/v1/predict", json={"texto": EXEMPLO})
        response.raise_for_status()
        result = response.json()
        assert set(result) == CHAVES
        assert result["classificacao"] in URGENCIAS
        assert result["provisorio"] is False
        assert result["versao_modelo"] == ready["versao_modelo"]
        assert result["confianca"] is None or 0 <= result["confianca"] <= 1
        assert result["mensagem"]

        invalid = client.post("/v1/predict", json={"texto": " "})
        assert invalid.status_code == 422
        assert invalid.json()["detail"] == "Entrada inválida."
    print("Smoke test OK: health, readiness, Swagger, OpenAPI, inferência real e validação.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    check(parser.parse_args().base_url)
