# Etapa 4: progresso

Arquivo de retomada. Leia antes de continuar a etapa em outra sessão.

| Fatia | Situação |
| --- | --- |
| Passo 0: estado atual | Concluído em 28/12/2026 |
| 1: instrumentação da API | Implementada |
| 2: Prometheus | Implementada |
| 3: Grafana | Implementada |
| 4: Docker Compose da monitoração | Implementada |
| 5: testes e validação | Concluída |
| 6: documentação | Concluída |

Branch: `feat/etapa-4-observabilidade`, com commits semânticos e entrada na `main` por
Pull Request.

## Passo 0: estado encontrado

| Parte | Onde |
| --- | --- |
| API (FastAPI) | `app/`: `/health`, `/ready`, `/v1/predict`; 1 worker Uvicorn |
| Imagem da API | `Dockerfile`, com `HEALTHCHECK` em `/ready` |
| Compose da API | `compose.yaml`; monta `./models` em `/app/models` (somente leitura) |
| Airflow | `orchestration/`; DAG `treinamento_modelo_urgencia` |
| Modelo | `models/urgency_model.npz` (não versionado; caminho em `MODEL_ARTIFACT_PATH`) |
| CI | `.github/workflows/ci.yml`: lint e testes, treino, Airflow, Docker |

Verificações, antes de qualquer edição na API:

| Verificação | Resultado |
| --- | --- |
| `ruff check` e `ruff format --check` | Passam |
| `pytest` | 123 passam, 4 pulados (dependem do Airflow e do modelo), cobertura de 93% |

Verificações do handoff da etapa 3 (as da API já incluem a fatia 1):

| Verificação | Resultado |
| --- | --- |
| Airflow com Docker | 4 serviços `healthy`, `airflow-init` com saída 0, sem erros de importação |
| `tests/test_airflow_dag.py` na imagem do Airflow | 4 passam |
| Execução da DAG (`etapa4_passo0`) | 5 tasks em `success`, cerca de 3 min 20 s |
| Build e subida da API | `healthy`; `scripts/smoke.py` passa |
| API usa o modelo da DAG | `/ready` e `models/model_metadata.json`: `linear_svc_calibrated-3ad0da1e760c` |

### Cuidados no ambiente local

- **Windows, terminal do VS Code:** se o caminho atual começar com `c:\` minúsculo, o build
  pelo Compose do Airflow falha com `additional privileges requested: --allow=fs.read`.
  Entre na pasta com `C:\` maiúsculo. Não é um defeito da etapa 3.
- **Porta 3000:** nesta máquina ela já é usada por outro projeto. A porta do Grafana
  precisa ser configurável.
- O projeto exige Python 3.11; o ambiente fica em `.venv` (ver README).

## Fatia 1: instrumentação da API

Código em `app/metrics.py`; `app/main.py` registra o middleware e expõe `/metrics`.

| Métrica | Tipo | O que mede |
| --- | --- | --- |
| `requisicoes_total` | Counter | Toda requisição recebida |
| `requisicao_duracao_segundos` | Histogram | Tempo de resposta, em segundos |
| `erros_total` | Counter | Só respostas 5xx |

As três têm os mesmos labels, sempre com valores de um conjunto fixo:

| Label | Valores |
| --- | --- |
| `metodo` | Métodos HTTP conhecidos; qualquer outro vira `OUTRO` |
| `rota` | Rota-template (`/v1/predict`); `nao_mapeada` para 404, `/docs` e `/openapi.json` |
| `status` | Código HTTP |

- Respostas 4xx aparecem em `requisicoes_total` com o próprio `status` e não entram em
  `erros_total`.
- `/health`, `/ready` e `/metrics` também são contadas, pois a especificação define
  requisição como toda chamada recebida. Os painéis podem filtrar por `rota`.
- `erros_total` de `POST /v1/predict` (500 e 503) começa em 0. Sem isso, o Prometheus não
  detectaria o primeiro erro após cada reinício da API.
- `/metrics` não tem autenticação. Localmente a API só é publicada em `127.0.0.1`; em uma
  implantação pública, o proxy deve bloquear essa rota (registrar nas limitações, fatia 6).

### Critérios e testes (`tests/test_metrics.py`)

A especificação não traz IDs; estes foram criados para rastrear os testes.

| ID | Critério |
| --- | --- |
| MET-01 | `/metrics` responde no formato Prometheus |
| MET-02 | Uma requisição incrementa o contador |
| MET-03 | O tempo de resposta é registrado no histograma |
| MET-04 | Respostas 5xx, inclusive exceções não tratadas, incrementam `erros_total`, que começa em 0 |
| MET-05 | Respostas 4xx são contadas à parte |
| MET-06 | Nenhum label contém texto do usuário |

O contrato de `/v1/predict` continua coberto por `tests/test_api.py`, sem alterações.

Buckets e medição que os justificou: [monitoramento.md](monitoramento.md#buckets-do-histograma).

## Fatia 2: configuração do Prometheus

`prometheus/prometheus.yml`: coleta a cada 5 s, com um job (`api`) apontando para
`api:8000`. O caminho `/metrics` é o padrão do Prometheus.

- **Nome do serviço:** na fatia 4, o serviço da API no Compose precisa se chamar `api`.
- **Intervalo de 5 s:** há um único alvo local, e os painéis reagem rápido na demonstração.
  Consultas com `rate()` devem usar uma janela de pelo menos 20 s (4 coletas).
- **Imagem validada:** `prom/prometheus:v3.17.0`.

Validação em 28/12/2026, com containers temporários em uma rede Docker (o Compose da stack
é a fatia 4):

| Verificação | Resultado |
| --- | --- |
| `promtool check config` | Configuração válida |
| `up` | 1 para `api:8000` |
| `requisicoes_total` após 12 chamadas válidas e 3 inválidas | 12 com status 200 e 3 com status 422 |
| `erros_total` sem falhas | 0 |
| Primeiro 503 após reiniciar a API sem modelo | `erros_total` = 1 e `increase(...[1m])` maior que 0 |
| Latência p95 com tráfego repetido | 2,7 ms |

**Limitação (registrar na fatia 6):** `requisicoes_total` e o histograma só surgem na
primeira chamada de cada rota e status. As chamadas feitas antes da primeira coleta dessas
séries não entram em `rate()`; por isso, depois de reiniciar a API, os painéis de
requisições e de latência só mostram valores a partir da segunda leva de chamadas. Os
totais ficam corretos. Na fatia 5, gere tráfego contínuo, e não uma rajada única.

## Fatia 3: Grafana

| Arquivo | Função |
| --- | --- |
| `grafana/provisioning/datasources/prometheus.yml` | Data source apontando para `http://prometheus:9090` |
| `grafana/provisioning/dashboards/dashboards.yml` | Carrega os dashboards de `/etc/grafana/dashboards` |
| `grafana/dashboards/api-laudos.json` | Dashboard "API de laudos" (`/d/laudos-api`) |

Os painéis consideram só `/v1/predict`, para que as coletas do Prometheus e os health checks
não se misturem às previsões:

| Painel | O que mostra |
| --- | --- |
| Total de requisições | Previsões desde o início da API (incluído depois, pedido na divisão do trabalho) |
| Taxa de requisições (req/s) | Previsões por segundo, por status |
| Latência p95 (ms) | p95 das respostas 200, medido dentro da API |
| Taxa de erros (%) | Respostas 5xx sobre o total; 4xx não são erros |

- A taxa de erros soma `erros_total` ao que não é 5xx em `requisicoes_total`, em vez de dividir
  uma métrica pela outra. Assim o resultado não passa de 100% quando a API reinicia já falhando.
- Sem requisições, os painéis ficam vazios.
- `timeInterval` do data source deve ser igual ao `scrape_interval` do Prometheus.
- Depois de editar o JSON do dashboard, reinicie o Grafana: nesta máquina (Windows), a edição
  não foi recarregada em 30 s com o container aberto.
- **Imagem validada:** `grafana/grafana:13.4.1`.

Validação em 28/12/2026, com containers temporários: dashboard provisionado, três painéis com
dados e taxa de erros indo de 0% a 88% durante a falha provocada (modelo ausente) e voltando
a 0%.

**Para a fatia 4:**

- O serviço do Prometheus precisa se chamar `prometheus`.
- Monte `provisioning/datasources` e `provisioning/dashboards` separadamente. Montar a pasta
  `provisioning` inteira esconde as subpastas `plugins` e `alerting` da imagem e gera erros no
  log do Grafana.
- A porta do Grafana precisa ser configurável (a 3000 está ocupada nesta máquina).

## Fatia 4: Docker Compose da monitoração

`monitoring/docker-compose.yml` sobe API, Prometheus e Grafana na mesma rede. Na raiz do
repositório, com `models/urgency_model.npz` já gerado:

```bash
cp monitoring/.env.example monitoring/.env   # defina GRAFANA_ADMIN_PASSWORD
docker compose -f monitoring/docker-compose.yml up -d --build
docker compose -f monitoring/docker-compose.yml down   # mantém os dados; -v apaga
```

| Serviço | Endereço padrão | Variável da porta |
| --- | --- | --- |
| API | <http://127.0.0.1:8000> | `API_PORT` |
| Prometheus | <http://127.0.0.1:9090> | `PROMETHEUS_PORT` |
| Grafana | <http://127.0.0.1:3000> | `GRAFANA_PORT` |

- **Senha do Grafana:** obrigatória em `monitoring/.env` (não versionado). Sem ela, o Compose
  não sobe e informa a variável que falta.
- **Modelo:** `MODELS_HOST_DIR` (padrão `../models`, a pasta em que a DAG publica), montado
  somente leitura. O build também exige `models/urgency_model.npz`, por causa do `Dockerfile`.
- **Healthcheck:** é o do `Dockerfile` da API (`/ready`). O Prometheus só inicia com a API
  saudável.
- **Persistência:** volumes `prometheus-data` e `grafana-data`.
- **Conflito de porta:** este Compose e o `compose.yaml` da raiz publicam a API na 8000. Use um
  por vez ou altere `API_PORT`.
- **Nesta máquina:** `monitoring/.env` já existe, com senha aleatória e `GRAFANA_PORT=3001`.

Validação em 28/12/2026:

| Verificação | Resultado |
| --- | --- |
| `up -d --build` | Saída 0; API `healthy`; nenhum `level=error` nos logs |
| API usa o modelo da DAG | `linear_svc_calibrated-3ad0da1e760c` em `/ready` e nos metadados |
| Rede do Compose | Prometheus coleta `http://api:8000/metrics`; Grafana consulta o Prometheus |
| Acesso ao Grafana sem login | 401 |
| `down` e `up` | Histórico preservado: 248 requisições antes e depois |

## Fatia 5: testes e validação

Resultados, capturas e roteiro em [`evidencias/etapa-4/`](evidencias/etapa-4/README.md). O
tráfego é gerado por `scripts/gerar_trafego.py`.

- Prometheus e Grafana refletiram o tráfego normal, a falha (503) e a recuperação.
- Os passos do CI passam localmente. O GitHub Actions só roda depois do push, então ainda não
  foi executado com estas mudanças.
- O job de Docker do CI também valida `monitoring/docker-compose.yml`.

## Fatia 6: documentação

Guia completo e handoff da etapa 5 em [monitoramento.md](monitoramento.md); resumo no README.

**Falta para encerrar a etapa:** Pull Request incorporado à `main` e
conferência do GitHub Actions no PR.
