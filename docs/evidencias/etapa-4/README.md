# Evidências da etapa 4 (monitoramento)

Validação executada em 28/12/2026, em Windows 11 com Docker Desktop, usando
`monitoring/docker-compose.yml` e o modelo publicado pela DAG do Airflow
(`linear_svc_calibrated-3ad0da1e760c`). O tráfego é sintético, gerado para teste; as métricas
são as medidas pela API durante a execução.

| Arquivo | O que mostra |
| --- | --- |
| [`grafana-dashboard.png`](grafana-dashboard.png) | Dashboard com tráfego normal, falha provocada e recuperação |
| [`prometheus-targets.png`](prometheus-targets.png) | Prometheus coletando `http://api:8000/metrics` (`UP`) |
| [`prometheus-requisicoes.png`](prometheus-requisicoes.png) | `requisicoes_total` crescendo, por status |
| [`comandos.txt`](comandos.txt) | Comandos, respostas enviadas, consultas ao Prometheus e trecho de `/metrics` |
| [`testes.txt`](testes.txt) | Lint, testes e demais passos do CI executados localmente |

## Resultados

| Fase | Respostas recebidas pelo cliente | Variação no Prometheus | Taxa de erros no Grafana |
| --- | --- | --- | --- |
| Tráfego normal (35 s) | 540 com 200, 60 com 422 | +540 e +60 em `requisicoes_total`; `erros_total` em 0 | 0% |
| API sem o modelo (15 s) | 231 com 503, 25 com 422 | +231 em `erros_total` | cerca de 90% |
| Recuperação (25 s) | 382 com 200, 42 com 422 | +382 e +42 em `requisicoes_total` | 0% |

A latência p95 ficou perto de 4,9 ms nas duas fases com o modelo disponível. Os contadores
voltam a zero quando o container da API é recriado, como se vê no gráfico do Prometheus; as
taxas do Grafana já consideram isso. Por isso o painel de total mostra 424: são as requisições
da última fase (382 + 42), depois que a API foi recriada.

A captura do dashboard foi refeita depois de acrescentar o painel de total, sobre os mesmos
dados e o mesmo período da execução.

## Como reproduzir

Na raiz do repositório, com a stack no ar e o ambiente Python do README ativo:

```bash
python scripts/gerar_trafego.py --segundos 35

# Falha: monta uma pasta sem o modelo e a API passa a responder 503.
MODELS_HOST_DIR=../docs docker compose -f monitoring/docker-compose.yml up -d api
python scripts/gerar_trafego.py --segundos 15

# Recuperação: volta à pasta configurada no .env.
docker compose -f monitoring/docker-compose.yml up -d api
python scripts/gerar_trafego.py --segundos 25
```

No PowerShell, a falha é provocada com:

```powershell
$env:MODELS_HOST_DIR = '../docs'
docker compose -f monitoring/docker-compose.yml up -d api
Remove-Item Env:MODELS_HOST_DIR   # antes da recuperação
```

Espere a API responder em <http://127.0.0.1:8000/health> antes de gerar tráfego depois de
cada `up -d api`.
