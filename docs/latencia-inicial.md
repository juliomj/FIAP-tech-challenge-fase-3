# Medição inicial da infraestrutura

## Escopo

Medição do caminho HTTP da API com `placeholder-v1`: validação, chamada do
predictor constante e serialização da resposta. **Não mede o modelo definitivo e
não é a baseline oficial da etapa 5.** Não deve ser usada para afirmar acurácia,
capacidade clínica ou ganho de otimização do modelo.

## Metodologia

- Endpoint: `POST /v1/predict`; texto sintético de 62 caracteres, JSON de 77 bytes.
- 20 requisições de aquecimento excluídas, seguidas de 200 requisições sequenciais.
- Concorrência 1, HTTP/1.1 com keep-alive, conexão reutilizada e proxies desativados.
- Tempo de parede no cliente com `perf_counter_ns()`, do envio até receber o corpo
  completo; a validação do JSON de resposta fica fora do intervalo cronometrado.
- Percentis pelo método **nearest-rank**. Estatísticas calculadas somente sobre
  sucessos; falhas são contadas separadamente e fazem o script terminar com erro.
- Um worker Uvicorn, sem `--reload`. Não houve controle de afinidade ou isolamento
  de CPU. Não é teste de estresse, capacidade máxima ou cold start.
- O script e as amostras estão em `scripts/benchmark.py` e `docs/benchmarks/`.

## Execução local observada

Data: **30/11/2026, 11:38:38 (America/Sao_Paulo)**, equivalente a
`2026-11-30T14:38:38Z`. Fonte completa:
[local-windows.json](benchmarks/local-windows.json).

Código medido: `b483923413133b529bb837fe7770b859079f9c2e`.
Host Windows build `10.0.26300`, Python 3.11.8, Uvicorn 0.55.0 e HTTPX 0.29.0;
processador identificado como Intel64 Family 6 Model 183 Stepping 1, com 32 CPUs
lógicas. RAM não coletada. Cliente e servidor no mesmo host, via
`http://127.0.0.1:8765`, sem Docker e sem acesso de rede externo.

| Indicador | Resultado |
| --- | ---: |
| Requisições medidas | 200 |
| Sucessos | 200 |
| Falhas | 0 |
| Mínimo | 0,6542 ms |
| Média | 0,7882 ms |
| p50 | 0,7704 ms |
| p95 | 0,9609 ms |
| p99 | 1,0483 ms |
| Máximo | 1,4457 ms |

## Docker no GitHub Actions

O job `Docker e medição da infraestrutura` constrói a imagem, inicia um container,
valida saúde/Swagger/contrato e executa a mesma medição. O artefato
`infrastructure-latency` contém `docker-ci.json` com amostras e
`docker-ci-environment.txt` com versões Docker, imagem, CPU e memória do runner.

O host local desta entrega não possui Docker instalado. A execução Linux em
container será evidenciada pelo run do CI e registrada aqui após sua conclusão.

## Como reproduzir

Instale `requirements-dev.txt` e inicie a API sem reload em um terminal:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Em outro terminal, com o mesmo ambiente virtual ativo:

```bash
python scripts/smoke.py
python scripts/benchmark.py --environment "Execucao local; 1 worker; sem reload" --output docs/benchmarks/repeticao-local.json
```

Para medir Docker, encerre a API local ou use outra porta; em seguida:

```bash
docker compose up --build -d
python scripts/smoke.py
python scripts/benchmark.py --environment "Docker local; 1 worker; descrever CPU e RAM do host" --output docs/benchmarks/repeticao-docker.json
docker compose down
```

Se `PORT` mudar, forneça `--base-url http://127.0.0.1:NOVA_PORTA` aos dois scripts.
Registre recursos e versão da imagem com o resultado. Não compare diretamente os
tempos de hosts distintos ou de execução nativa e Docker como se fossem uma
avaliação de otimização.

## Limitações e baseline futura

O simulador tem custo computacional mínimo. As medições em loopback não incluem
TLS, ALB, tráfego real, autenticação, armazenamento ou carga do modelo. O runner
do CI é compartilhado e seus recursos variam. Uma rodada curta e sem concorrência
não demonstra um SLO, disponibilidade, throughput máximo ou comportamento sob pico.

Na etapa 5, registrar modelo e dataset versionados, recursos de CPU/GPU/RAM,
versões, tamanho de entrada, concorrência, aquecimento, cold start, falhas e
percentis. Comparações de desempenho devem preservar essas condições.
