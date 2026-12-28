# Monitoramento e observabilidade (etapa 4)

A API expõe métricas em `/metrics`, o Prometheus as coleta a cada 5 segundos e o Grafana as
mostra em um dashboard. Um Docker Compose próprio, separado do Airflow, sobe os três serviços.

```mermaid
flowchart LR
    C[Cliente] -->|127.0.0.1:8000| API[api\nFastAPI + modelo]
    M[[models/\npublicado pelo treino ou pela DAG]] -->|somente leitura| API
    P[prometheus] -->|GET api:8000/metrics a cada 5 s| API
    G[grafana] -->|consultas PromQL| P
    U[Navegador] -->|127.0.0.1:3000| G
```

| Item | Local |
| --- | --- |
| Métricas da API | [`app/metrics.py`](../app/metrics.py), registradas em [`app/main.py`](../app/main.py) |
| Testes das métricas | [`tests/test_metrics.py`](../tests/test_metrics.py) |
| Coleta | [`prometheus/prometheus.yml`](../prometheus/prometheus.yml) |
| Fonte de dados e carga do dashboard | [`grafana/provisioning/`](../grafana/provisioning/) |
| Dashboard (JSON) | [`grafana/dashboards/api-laudos.json`](../grafana/dashboards/api-laudos.json) |
| Docker Compose e variáveis | [`monitoring/`](../monitoring/) |
| Gerador de tráfego | [`scripts/gerar_trafego.py`](../scripts/gerar_trafego.py) |
| Evidências | [`docs/evidencias/etapa-4/`](evidencias/etapa-4/README.md) |

## Subir e encerrar a stack

Pré-requisitos: Docker com Compose v2 e o modelo em `models/urgency_model.npz`. O modelo não é
versionado; gere-o pelo [treino local](../README.md#treinar-o-modelo) ou pela
[DAG do Airflow](airflow.md). Sem ele, o build da API falha.

Todos os comandos são executados na raiz do repositório.

1. Crie o arquivo de variáveis e defina `GRAFANA_ADMIN_PASSWORD` nele:

   ```bash
   cp monitoring/.env.example monitoring/.env
   ```

2. Suba a stack:

   ```bash
   docker compose -f monitoring/docker-compose.yml up -d --build
   docker compose -f monitoring/docker-compose.yml ps
   ```

   A API deve aparecer como `healthy`. O Prometheus só inicia depois disso.

3. Para encerrar:

   ```bash
   docker compose -f monitoring/docker-compose.yml down      # mantém histórico e usuários
   docker compose -f monitoring/docker-compose.yml down -v   # apaga também os volumes
   ```

Depois de um novo treino, reinicie a API para carregar o modelo:
`docker compose -f monitoring/docker-compose.yml restart api`.

### Endereços e variáveis

As portas são publicadas somente em `127.0.0.1`.

| Serviço | Endereço padrão | Variável da porta |
| --- | --- | --- |
| API | <http://127.0.0.1:8000/docs> | `API_PORT` |
| Métricas | <http://127.0.0.1:8000/metrics> | `API_PORT` |
| Prometheus | <http://127.0.0.1:9090> | `PROMETHEUS_PORT` |
| Grafana | <http://127.0.0.1:3000> | `GRAFANA_PORT` |

| Outras variáveis | Padrão | Função |
| --- | --- | --- |
| `GRAFANA_ADMIN_PASSWORD` | sem padrão, obrigatória | Senha do Grafana |
| `GRAFANA_ADMIN_USER` | `admin` | Usuário do Grafana |
| `MODELS_HOST_DIR` | `../models` | Pasta do modelo no host, relativa a `monitoring/` |

A senha só vale na primeira inicialização. Para trocá-la depois, use a interface do Grafana ou
apague os volumes com `down -v`.

### Problemas comuns

| Sintoma | Solução |
| --- | --- |
| `required variable GRAFANA_ADMIN_PASSWORD is missing` | Defina a senha em `monitoring/.env` |
| `port is already allocated` | Altere a porta em `monitoring/.env`. O `compose.yaml` da raiz também usa a 8000: rode um de cada vez |
| Build falha em `COPY models/urgency_model.npz` | Gere o modelo antes |
| `additional privileges requested: --allow=fs.read` (Windows) | O terminal está em `c:\` minúsculo. Entre na pasta com `C:\` maiúsculo |

## Ver o dashboard

1. Abra <http://127.0.0.1:3000/d/laudos-api> e entre com o usuário e a senha de
   `monitoring/.env`. É um usuário local; não é preciso ter conta na Grafana.
2. Gere tráfego sintético, com o [ambiente Python](../README.md#execução-local) ativo:

   ```bash
   python scripts/gerar_trafego.py --segundos 60
   ```

   A cada 10 requisições, uma é inválida (422). Se mudou `API_PORT`, use `--base-url`.
3. Os painéis se atualizam a cada 5 segundos.

Para ver o painel de erros reagir, siga o roteiro de falha das
[evidências](evidencias/etapa-4/README.md#como-reproduzir).

| Painel | O que mostra |
| --- | --- |
| Total de requisições | Previsões recebidas desde que a API foi iniciada |
| Taxa de requisições (req/s) | Previsões por segundo, por status |
| Latência p95 (ms) | Tempo em que 95% das previsões bem-sucedidas (200) respondem |
| Taxa de erros (%) | Respostas 5xx sobre o total de previsões |

Os painéis consideram só `/v1/predict`, para não misturar previsões com health checks e coletas.

## Métricas

| Métrica | Tipo | O que mede |
| --- | --- | --- |
| `requisicoes_total` | Counter | Requisições recebidas |
| `requisicao_duracao_segundos` | Histogram | Tempo de resposta, em segundos |
| `erros_total` | Counter | Respostas com status 5xx |

### Definições

- **Requisição:** toda chamada recebida pela API, inclusive `/health`, `/ready` e `/metrics`.
- **Erro:** resposta com status **5xx**. Respostas **4xx** são falhas de quem chamou: aparecem em
  `requisicoes_total` com o próprio `status` e **não** entram em `erros_total`.
- **Rota-template:** o caminho como definido no código, por exemplo `/v1/predict`. Nunca a URL
  recebida, que poderia conter identificadores ou texto do usuário.

### Labels

As três métricas usam os mesmos labels, sempre com valores de um conjunto fixo. O texto do laudo
não é registrado em métricas nem em logs.

| Label | Valores |
| --- | --- |
| `metodo` | Métodos HTTP conhecidos; qualquer outro vira `OUTRO` |
| `rota` | Rota-template; `nao_mapeada` para 404, `/docs` e `/openapi.json` |
| `status` | Código HTTP |

### Buckets do histograma

Limites em ms: 0,5, 1, 2, 3, 5, 7,5, 10, 15, 20, 30, 50, 75, 100, 150, 250, 500 e 1000.

Foram definidos a partir do tempo medido dentro da API (container, 1 worker, modelo real, 400
requisições por cenário), em ms:

| Clientes simultâneos | Caracteres | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 120 | 1,75 | 3,0 | 3,5 |
| 1 | 1.500 | 2,5 | 4,0 | 4,75 |
| 1 | 20.000 | 6,0 | 12,5 | 15,75 |
| 4 | 120 | 5,0 | 7,75 | 9,5 |
| 4 | 1.500 | 22,25 | 30,0 | 34,75 |
| 4 | 20.000 | 20,75 | 31,25 | 37,75 |
| 10 | 120 | 41,25 | 65,0 | 75,0 |
| 10 | 1.500 | 16,0 | 22,0 | 25,5 |
| 10 | 20.000 | mais de 100 | mais de 100 | mais de 100 |

- **De 1 a 100 ms**, onde está quase toda a latência, os limites são próximos: o Prometheus
  estima o p95 dentro do bucket, e buckets largos dariam uma estimativa ruim.
- **0,5 e 1 ms** deixam espaço para a otimização da etapa 5.
- **De 150 ms a 1 s** ficam a sobrecarga e as anomalias.

A medição serviu para escolher os limites e varia entre execuções. Não é uma baseline de
desempenho.

## Decisões técnicas

- **Middleware único.** Mede todas as rotas, inclusive as que falham, sem alterar o código de
  predição nem o contrato da API.
- **`erros_total` começa em 0** para `/v1/predict` (500 e 503). Sem isso, o Prometheus não
  detectaria o primeiro erro depois de cada reinício.
- **Coleta a cada 5 s.** Há um só alvo, local, e o dashboard reage rápido. Se mudar o intervalo,
  altere também `timeInterval` na fonte de dados do Grafana.
- **Taxa de erros calculada como `5xx / (5xx + demais)`**, com os 5xx vindos de `erros_total`.
  Assim o valor não passa de 100% quando a API reinicia já falhando.
- **Healthcheck reaproveitado do `Dockerfile`** (`/ready`), usado no `depends_on` do Prometheus.
- **Dashboard e fonte de dados por arquivo.** Nada precisa ser configurado pela interface.

## Validação

| Verificação | Como |
| --- | --- |
| Métricas da API | `python -m pytest tests/test_metrics.py --no-cov` |
| Prometheus coleta a API | <http://127.0.0.1:9090/targets> mostra `api` como `UP` |
| Requisições contadas | Consulta `requisicoes_total` no Prometheus, antes e depois de gerar tráfego |
| Sintaxe do Compose | `docker compose -f monitoring/docker-compose.yml config --quiet`; também roda no CI |

## Limitações conhecidas

- **Início das séries.** Depois de reiniciar a API, a primeira leva de chamadas não aparece na
  taxa nem no p95, porque o Prometheus precisa de uma leitura anterior para comparar. Os totais
  ficam corretos. Gere tráfego contínuo, e não uma rajada única.
- **Contadores em memória.** Voltam a zero quando a API reinicia, e o painel de total também. As
  taxas já compensam o reinício.
- **Um worker.** Com vários processos Uvicorn, cada um teria seus próprios contadores; seria
  preciso usar o modo multiprocesso do `prometheus_client`.
- **`/metrics` sem autenticação.** Aceitável com a API publicada só em `127.0.0.1`. Em uma
  implantação pública, o proxy deve bloquear essa rota.
- **Sem alertas.** Não há Alertmanager nem regras de alerta.
- **Edição do dashboard.** Depois de alterar o JSON, reinicie o Grafana. Alterações feitas pela
  interface não são gravadas no arquivo.

## Handoff para a etapa 5

- **Iniciar e encerrar:** comandos em [Subir e encerrar a stack](#subir-e-encerrar-a-stack).
- **Portas:** API 8000, Prometheus 9090 e Grafana 3000, configuráveis em `monitoring/.env`.
- **Dashboard:** `/d/laudos-api` no Grafana; o JSON está em `grafana/dashboards/api-laudos.json`.
- **Gerar requisições:** `python scripts/gerar_trafego.py --segundos 60`.

**Não altere o formato das métricas:** nomes, tipos, labels, unidade (segundos) e buckets. O
dashboard depende deles, e mudar os buckets impede comparar a latência antes e depois da
otimização. As métricas são registradas no middleware, fora do modelo, então trocar o modelo por
ONNX ou por uma versão quantizada não exige mudança em `app/metrics.py`. Os testes de
`tests/test_metrics.py` precisam continuar passando.

**Ao comparar latências:**

- O histograma mede o **tempo total da API** (validação, inferência e serialização). A latência
  isolada do modelo precisa de um benchmark próprio.
- As métricas não identificam a versão do modelo. Rode a versão original e a otimizada em
  períodos separados, com o mesmo tráfego, e anote os horários.
- O p95 do dashboard é uma estimativa por bucket. Para números finais, use
  [`scripts/benchmark.py`](../scripts/benchmark.py), que guarda cada amostra.
