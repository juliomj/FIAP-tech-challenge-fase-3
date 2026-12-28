# Tech Challenge — Fase 3

[![CI](https://github.com/juliomj/FIAP-tech-challenge-fase-3/actions/workflows/ci.yml/badge.svg)](https://github.com/juliomj/FIAP-tech-challenge-fase-3/actions/workflows/ci.yml)

API de classificação de urgência de laudos em `normal`, `atencao` e `urgente`,
construída em etapas sequenciais.

| Etapa | Foco | Situação |
| --- | --- | --- |
| 1 | Fundação, arquitetura, API, Docker e CI | Entregue |
| 2 | Dados, modelagem e integração do classificador | Entregue |
| 3 | Airflow e orquestração do treinamento | Entregue ([docs/airflow.md](docs/airflow.md)) |
| 4 | Monitoramento e observabilidade | Entregue ([docs/monitoramento.md](docs/monitoramento.md)) |
| 5 | Otimização, benchmark e entrega | Próxima ([handoff](docs/monitoramento.md#handoff-para-a-etapa-5)) |

**Projeto acadêmico.** O modelo classifica o **assunto** de resumos de literatura
médica em inglês e deriva a urgência por uma regra do projeto, sem validação
clínica. A saída não deve ser usada para triagem, diagnóstico ou decisão clínica.

## Execução local

Pré-requisitos: Git e Python **3.11**. Docker Engine/Desktop com containers Linux
e Docker Compose v2 são necessários apenas para a execução em container.

```bash
git clone https://github.com/juliomj/FIAP-tech-challenge-fase-3.git
cd FIAP-tech-challenge-fase-3
python -m venv .venv
```

Ative o ambiente no PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

No Linux/macOS:

```bash
source .venv/bin/activate
```

Se a ativação for bloqueada no Windows, use `.\.venv\Scripts\python.exe` no lugar
de `python` nos comandos seguintes. Caso seu executável seja `python3` ou `py -3.11`,
use-o para criar o ambiente virtual.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

### Treinar o modelo

O artefato do modelo **não é versionado**: ele precisa ser gerado antes de iniciar a
API ou construir a imagem Docker. A partir da raiz do repositório:

```bash
python -m model.prepare_data   # baixa, valida, limpa e grava data/processed/
python -m model.train_model    # seleciona, treina, avalia e exporta o modelo
```

Não é necessário fornecer credenciais para baixar o dataset. O treino gera
`models/urgency_model.npz` (usado pela API) e o relatório em `docs/reports/`.
Detalhes em [docs/modelo.md](docs/modelo.md).

O mesmo treino pode ser orquestrado pelo Airflow, que publica o artefato no mesmo
`models/` (ver [Orquestração com Airflow](#orquestração-com-airflow)).

### Iniciar a API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

O `--reload` é apenas para desenvolvimento. O modelo é carregado na inicialização;
por padrão, a API procura `models/urgency_model.npz` (variável `MODEL_ARTIFACT_PATH`).
As dependências estão separadas em `requirements.txt` (execução da API),
`requirements-train.txt` (treino) e `requirements-dev.txt` (ambos, mais testes e lint).

| Recurso | Endereço |
| --- | --- |
| Swagger UI | <http://127.0.0.1:8000/docs> |
| OpenAPI | <http://127.0.0.1:8000/openapi.json> |
| Saúde do processo | <http://127.0.0.1:8000/health> |
| Disponibilidade do modelo | <http://127.0.0.1:8000/ready> |
| Métricas (Prometheus) | <http://127.0.0.1:8000/metrics> |
| Inferência | `POST http://127.0.0.1:8000/v1/predict` |

Exemplo no PowerShell (o modelo foi treinado com texto em inglês):

```powershell
$payload = @{ texto = 'Randomized trial of chemotherapy in patients with metastatic breast cancer.' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/predict' -ContentType 'application/json; charset=utf-8' -Body $payload
```

Exemplo com cURL no Linux/macOS:

```bash
curl -X POST http://127.0.0.1:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"texto":"Randomized trial of chemotherapy in patients with metastatic breast cancer."}'
```

## Dataset

O **Medical Abstracts TC Corpus** reúne 14.438 resumos (abstracts) de artigos
médicos em inglês, cada um anotado com uma de 5 categorias de condições
clínicas. O corpus é distribuído com divisão oficial em treino (11.550) e
teste (2.888). Cada registro tem apenas duas colunas: `condition_label`
(inteiro de 1 a 5) e `medical_abstract` (texto do resumo, que começa pelo
título do artigo).

O dataset **não possui rótulo de urgência**. O alvo deste projeto (`urgencia`)
é **derivado** de `condition_label` por um mapeamento definido por nós
(ver [Mapeamento de urgência](#mapeamento-de-urgência)). O modelo recebe
`medical_abstract` como entrada, prevê a categoria e a urgência é obtida pelo
mapeamento sobre a categoria prevista.

- Fonte original: [Medical-Abstracts-TC-Corpus (GitHub)](https://github.com/sebischair/Medical-Abstracts-TC-Corpus),
  também disponível no [Hugging Face](https://huggingface.co/datasets/TimSchopf/medical_abstracts)
  (cópia no [Kaggle](https://www.kaggle.com/datasets/saharalaa/medical-abstracts-tc-corpus),
  usada pelo download automático).
- Licença: **CC BY-SA 3.0**.
- Referência: Schopf, T., Braun, D. & Matthes, F. (2023). *Evaluating
  Unsupervised Text Classification: Zero-Shot and Similarity-Based Approaches*.
  Proceedings of NLPIR 2022. ACM. [DOI: 10.1145/3582768.3582795](https://doi.org/10.1145/3582768.3582795).

O pré-processamento remove duplicatas, textos com rótulos conflitantes e a
sobreposição entre treino e teste; por isso o conjunto efetivo usado no modelo é
menor que o original (ver [docs/modelo.md](docs/modelo.md#pré-processamento)).

### Distribuição original

| `condition_label` | `condition_name`                  | Treino | Teste | Total  |
|:-----------------:|-----------------------------------|-------:|------:|-------:|
| 1                 | neoplasms                         | 2.530  | 633   | 3.163  |
| 2                 | digestive system diseases         | 1.195  | 299   | 1.494  |
| 3                 | nervous system diseases           | 1.540  | 385   | 1.925  |
| 4                 | cardiovascular diseases           | 2.441  | 610   | 3.051  |
| 5                 | general pathological conditions   | 3.844  | 961   | 4.805  |
|                   | **Total**                         | 11.550 | 2.888 | 14.438 |

### Mapeamento de urgência

| `condition_label` | `condition_name`                | `urgencia` |
|:-----------------:|---------------------------------|:----------:|
| 1                 | neoplasms                       | `urgente`  |
| 4                 | cardiovascular diseases         | `urgente`  |
| 2                 | digestive system diseases       | `atencao`  |
| 3                 | nervous system diseases         | `atencao`  |
| 5                 | general pathological conditions | `normal`   |

Distribuição resultante no dataset original (total): `urgente` 6.214 (43,0%),
`normal` 4.805 (33,3%) e `atencao` 3.419 (23,7%). As proporções são praticamente
iguais em treino e teste. As três classes são razoavelmente balanceadas, sem uma
classe minoritária extrema.

#### Critério

O critério é a **criticidade clínica típica e a sensibilidade ao tempo** das
condições que cada categoria costuma agrupar. As categorias originais
correspondem a grandes grupos de doenças e, a partir disso, atribuímos o nível
de urgência mais provável para o grupo:

- **`urgente`: neoplasias e doenças cardiovasculares.** São grupos em que o
  atraso na identificação e no tratamento tem maior impacto em desfecho e
  mortalidade. Em cardiovascular estão eventos agudos de janela de tempo curta
  (infarto, AVC isquêmico, arritmias graves, embolia). Em neoplasias, a
  detecção e o início precoce do tratamento são determinantes para o prognóstico.
- **`atencao`: doenças do sistema digestivo e do sistema nervoso.** São grupos
  heterogêneos, com condições graves (hemorragia digestiva, apendicite,
  meningite, crises epilépticas) ao lado de muitas condições crônicas ou de
  evolução lenta (refluxo, doença inflamatória intestinal, enxaqueca,
  neurodegeneração). Exigem acompanhamento e avaliação, mas, em média, com menos
  pressão de tempo que o nível anterior.
- **`normal`: condições patológicas gerais.** É uma categoria residual e ampla
  (processos inflamatórios, infecções, alterações patológicas inespecíficas),
  sem foco em um órgão ou emergência específicos. É o nível-base.

#### Limitações

1. **Não existe verdade de campo para urgência.** `condition_label` descreve o
   **assunto** do resumo, não a gravidade ou a prioridade de atendimento. O
   mapeamento é uma regra de negócio assumida por nós, e não uma anotação
   clínica. A mesma categoria contém casos de urgências muito diferentes (um
   artigo sobre hipertensão crônica e outro sobre infarto agudo têm o mesmo
   rótulo).
2. **O alvo é uma função determinística da categoria.** O modelo, na prática,
   aprende a identificar o tema do texto e a aplicar o mapeamento. Seu desempenho
   está limitado pela dificuldade da classificação em 5 classes (sobretudo pela
   ambiguidade da classe 5) e **mede fidelidade ao mapeamento, não acerto
   clínico**.

## Modelo

O classificador é um pipeline do scikit-learn (limpeza de texto, TF-IDF e
classificador linear). A família e os hiperparâmetros são escolhidos
automaticamente por busca em grade com validação cruzada, usando somente o treino,
e o conjunto de teste é usado uma única vez na avaliação. O modelo e o
pré-processamento são exportados em um único artefato, `models/urgency_model.npz`.

- Dados, pré-processamento, algoritmo, artefato e como treinar e carregar:
  [docs/modelo.md](docs/modelo.md).
- Resultados e limitações do modelo treinado (gerados a cada treino):
  [docs/reports/model_report.md](docs/reports/model_report.md).

## Contrato da API

Entrada JSON com um único campo obrigatório, `texto`: string de **1 a 20.000
caracteres**, contando após remover espaços nas extremidades. Tipos diferentes de
string, textos vazios e campos extras são rejeitados com HTTP `422`.

Exemplo de resposta HTTP `200` (valores ilustrativos):

```json
{
  "classificacao": "normal",
  "provisorio": false,
  "versao_modelo": "linear_svc_calibrated-536adc675fea",
  "confianca": 0.4067978173443032,
  "mensagem": "Categoria prevista: general pathological conditions; a urgência é derivada dessa categoria por regra do projeto. Modelo experimental; não utilizar para decisão clínica."
}
```

`classificacao` é um dos valores `normal`, `atencao` ou `urgente` (sem acento no
JSON). O contrato detalhado, a semântica de cada campo, os erros `422`/`500` e as
regras de compatibilidade estão em [docs/contrato-api.md](docs/contrato-api.md).
Falhas internas retornam uma mensagem genérica; erros de validação não devolvem o
conteúdo do laudo.

## Execução em Docker

O artefato do modelo precisa existir em `models/` **antes** de construir a imagem
(ver [Treinar o modelo](#treinar-o-modelo)).

```bash
docker compose up --build -d
docker compose ps
docker compose logs api
```

O Compose monta `./models` em `/app/models` somente leitura, então a API usa o
artefato mais recente de `models/`, inclusive o publicado pela DAG do Airflow. Como o
modelo é carregado só na inicialização, após um novo treino execute
`docker compose restart api`.

A porta interna é **8000**, publicada por padrão apenas em `127.0.0.1:8000`.
Para mudar a porta externa, copie `.env.example` para `.env` e altere `PORT`.
O `.env` é lido pelo Compose; não configura automaticamente o Uvicorn local.

```bash
docker compose down
```

Alternativa sem Compose:

```bash
docker build -t laudos-api .
docker run --rm --name laudos-api -p 127.0.0.1:8000:8000 laudos-api
```

A imagem usa Python 3.11, dependências de execução, usuário sem privilégios e
`HEALTHCHECK` em `/ready`. O Compose também aplica sistema de arquivos somente
leitura, `/tmp` temporário e `no-new-privileges`. O serviço usa um worker;
o dimensionamento com o modelo real será medido na etapa 5.

## Estrutura e padrões

```text
app/
  __init__.py           # versão da aplicação
  main.py               # rotas, dependências e tratamento de erros
  schemas.py            # contrato de entrada, saída e classes
  predictor.py          # interface do predictor e integração com o modelo
  model_artifact.py     # leitura e verificação do artefato .npz
  settings.py           # variáveis de ambiente (MODEL_ARTIFACT_PATH etc.)
  errors.py             # erros da aplicação
  metrics.py            # métricas Prometheus das requisições
model/
  config.py             # constantes de dados, pré-processamento, treino e caminhos
  prepare_data.py       # download, validação, limpeza e filtros
  train_model.py        # seleção, avaliação, relatório e gravação das saídas
  export_model.py       # exportação e verificação do artefato .npz
  urgency_model.py      # classe usada na avaliação do modelo
  pipeline.py           # etapas do treino como funções independentes (tasks do Airflow)
orchestration/
  compose.yaml          # ambiente Airflow (separado do Compose da API)
  Dockerfile            # imagem do Airflow com dependências de treino e model/
  .env.example
  dags/
    treinamento_modelo_urgencia.py
monitoring/
  docker-compose.yml    # API, Prometheus e Grafana
  .env.example
prometheus/
  prometheus.yml        # coleta das métricas da API
grafana/
  provisioning/         # fonte de dados e carga do dashboard
  dashboards/           # dashboard em JSON
data/                   # gerado: raw/, processed/ e runs/ (intermediários de execuções)
models/                 # gerado: urgency_model.npz, model_metadata.json e reports/ (Airflow)
tests/                  # testes da API, das métricas, do artefato, das etapas do treino e da DAG
scripts/
  benchmark.py          # medição HTTP reproduzível, com amostras brutas
  smoke.py              # verificação de API em execução
  gerar_trafego.py      # tráfego sintético para ver as métricas
docs/
  modelo.md             # dataset, pré-processamento, modelo, artefato e treino
  airflow.md            # ambiente Airflow, DAG, persistência e handoff da etapa 4
  monitoramento.md      # métricas, Prometheus, Grafana e handoff da etapa 5
  etapa4-progresso.md   # registro do desenvolvimento da etapa 4
  contrato-api.md
  handoff-etapa-3.md
  latencia-inicial.md
  reports/              # gerado: model_report.md e metrics.json
  benchmarks/           # evidências de medição
  evidencias/etapa-3/   # evidências da execução da DAG
  evidencias/etapa-4/   # evidências do monitoramento
.github/
  workflows/ci.yml
  pull_request_template.md
Dockerfile
compose.yaml
requirements.txt        # execução da API
requirements-train.txt  # treino (local, CI e imagem do Airflow)
requirements-dev.txt
pyproject.toml
.env.example
```

Rotas cuidam do HTTP; schemas validam o contrato; o predictor concentra a
inferência; `model/` treina e exporta o modelo; `orchestration/` orquestra o treino
com Airflow. Código em Python 3.11, formatação e lint via Ruff. Não versionar `.env`, laudos reais, ambientes virtuais, datasets ou
artefatos de modelo: `data/` e `models/` são gerados pelo código em `model/`.

## Orquestração com Airflow

O treinamento é orquestrado por uma DAG do Apache Airflow 3.3.2, executada em um
ambiente Docker Compose próprio (PostgreSQL, api-server, scheduler e dag-processor,
com LocalExecutor). A partir da raiz do repositório:

```bash
docker compose -f orchestration/compose.yaml up -d --build
```

Interface em <http://127.0.0.1:8080> (usuário e senha `airflow`). A DAG
`treinamento_modelo_urgencia` é disparada sob demanda e tem cinco tasks, que reutilizam
os scripts de `model/`:

```text
carregar_dados -> preparar_dados -> treinar_modelo -> avaliar_modelo -> salvar_artefato
```

O artefato só é publicado se o modelo superar o baseline e o macro-F1 de urgência
mínimo (parâmetro `min_urgency_macro_f1`, padrão 0,70). Ele é gravado em `models/` do
repositório, o mesmo diretório lido pela API; dataset, logs e metadados do Airflow
ficam em volumes Docker e sobrevivem à reinicialização dos containers.

```bash
docker compose -f orchestration/compose.yaml down
```

Configuração, variáveis de ambiente, estrutura da DAG, persistência, validação e
limitações: [docs/airflow.md](docs/airflow.md). Evidências da execução:
[docs/evidencias/etapa-3](docs/evidencias/etapa-3/README.md).

## Monitoramento com Prometheus e Grafana

A API expõe em `/metrics` o total de requisições, o tempo de resposta e os erros. Um Docker
Compose próprio sobe API, Prometheus e Grafana, com o dashboard já configurado. O modelo
precisa existir em `models/` (ver [Treinar o modelo](#treinar-o-modelo)).

```bash
cp monitoring/.env.example monitoring/.env   # defina GRAFANA_ADMIN_PASSWORD no arquivo
docker compose -f monitoring/docker-compose.yml up -d --build
python scripts/gerar_trafego.py --segundos 60
```

| Serviço | Endereço |
| --- | --- |
| Dashboard no Grafana | <http://127.0.0.1:3000/d/laudos-api> (usuário `admin` e a senha definida no `.env`) |
| Prometheus | <http://127.0.0.1:9090> |
| Métricas da API | <http://127.0.0.1:8000/metrics> |

São considerados **erros** apenas as respostas **5xx**. Respostas 4xx, como uma entrada
inválida, são contadas à parte, pelo label `status` de `requisicoes_total`.

Este Compose e o da raiz publicam a API na mesma porta (8000): rode um de cada vez ou altere
`API_PORT` em `monitoring/.env`.

```bash
docker compose -f monitoring/docker-compose.yml down
```

Métricas, buckets, variáveis, problemas comuns, limitações e handoff:
[docs/monitoramento.md](docs/monitoramento.md). Evidências:
[docs/evidencias/etapa-4](docs/evidencias/etapa-4/README.md).

## Arquitetura proposta em AWS

**Decisão:** API síncrona em containers no **Amazon ECS com AWS Fargate**,
atrás de um **Application Load Balancer (ALB)**. A arquitetura abaixo é uma
**proposta** para implantação futura; o projeto não provisiona recursos na nuvem.
O que está efetivamente implementado é a API containerizada com o modelo local, o
ambiente Airflow de treinamento e o monitoramento com Prometheus e Grafana, todos
executados em Docker.

Premissas: envio de um laudo por requisição, retorno imediato ao sistema chamador,
modelo executável em CPU e tráfego ainda desconhecido. O volume, o orçamento e o SLO
de latência precisam ser definidos antes do dimensionamento, e a baseline de latência
do modelo será medida na etapa 5. Não se assume garantia clínica ou de desempenho.

```mermaid
flowchart LR
    C[Cliente autorizado] -->|HTTPS 443 / JSON| ALB[Application Load Balancer]
    ALB -->|HTTP 8000 /v1/predict| API[FastAPI no ECS Fargate\nsub-redes privadas em 2 AZs]
    API -->|chamada Python em memória| M[Predictor / modelo carregado]
    M -->|classificação| API
    API -->|JSON| ALB
    ALB -->|HTTPS| C
    ECR[Amazon ECR] -. imagem versionada .-> API
    S3[S3 privado: artefatos versionados] -. carga na inicialização .-> M
    API -->|métricas e logs técnicos| CW[Amazon CloudWatch]
```

1. Um cliente autorizado envia o texto por HTTPS. Em produção, autenticação e
   autorização deverão ser acrescentadas; a API didática atual não as implementa.
2. O ALB termina TLS e encaminha a requisição à tarefa saudável na porta 8000.
   Security groups restringem a entrada nas tarefas ao ALB.
3. O FastAPI valida o JSON e chama o predictor no mesmo processo. O modelo é
   carregado uma vez por processo, na inicialização, e o readiness depende dessa
   carga.
4. A classificação volta na mesma conexão HTTP. Laudos não são persistidos nesta
   versão. Uma tarefa não depende de estado de sessão da outra.
5. Imagens ficam no ECR. Na proposta, o artefato do modelo fica em S3 privado, com
   versão e checksum fixados na implantação; a identidade da tarefa concede apenas a
   leitura necessária. Hoje o artefato é lido do sistema de arquivos local. Logs
   registram estado técnico, sem corpo de laudos.

O ECS admite serviços Fargate atrás de ALB e substitui tarefas consideradas
não saudáveis. A implantação deverá configurar explicitamente os health checks na
definição da tarefa e no target group; o `HEALTHCHECK` local não substitui essa
configuração. [Serviços ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs_services.html),
[balanceamento](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/service-load-balancing.html),
[health check](https://docs.aws.amazon.com/AmazonECS/latest/APIReference/API_HealthCheck.html).

| Critério | Escolha e consequência |
| --- | --- |
| Latência | Tarefas aquecidas e modelo em memória; carregar o artefato no startup evita download por requisição. O desempenho real será medido na etapa 5. |
| Escalabilidade | API sem estado permite aumentar tarefas. Proposta inicial: políticas por CPU/memória e ajuste após teste de carga. |
| Disponibilidade | Proposta de produção: ao menos duas tarefas distribuídas em duas zonas, health checks e substituição automática. Não há disponibilidade garantida medida neste projeto. |
| Custo | Fargate e ALB têm custo recorrente; incluir ECR, S3, logs, tráfego e egress das sub-redes privadas (NAT ou endpoints VPC) no orçamento. Laboratório local evita esse gasto. |
| Simplicidade | O mesmo container atende ao desenvolvimento e à proposta de nuvem; elimina administração de hosts e cluster Kubernetes. |
| Limitação | Modelo que exigir GPU ou recursos incompatíveis deverá motivar nova decisão sobre hospedagem e capacidade. |

O ECS Service Auto Scaling usa Application Auto Scaling e pode considerar métricas
de CPU/memória do CloudWatch. As metas exatas e os limites serão definidos após a
medição do modelo. [Documentação de auto scaling](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/service-auto-scaling.html).

### Real-time versus batch

| Aspecto | Real-time (escolhido) | Batch (alternativa futura) |
| --- | --- | --- |
| Uso | Um laudo com resposta imediata para o cliente | Reclassificar histórico ou processar grandes conjuntos |
| Fluxo | HTTP → API → predictor → resposta | S3/fila → worker → resultado persistido |
| Espera | Uma requisição, limitada por processamento e rede | Inclui fila, agendamento e processamento |
| Escala | Número de tarefas e capacidade por requisição | Workers por volume pendente; permite agrupar entradas |
| Custo | Capacidade aquecida para reduzir espera | Execução sob demanda pode aproveitar lotes e tolerância à espera |
| Complexidade | Contrato síncrono simples | Exige job ID, status, retries, idempotência e armazenamento de resultados |

O requisito de receber um texto e responder com uma classe favorece **real-time**.
Batch é adequado para avaliação offline e reprocessamento, mas não substitui o
endpoint atual. Se necessário no futuro, um worker poderá reutilizar o mesmo
predictor, mantendo o contrato HTTP existente. Não há fila ou pipeline batch
implementado.

Fargate foi escolhido por acomodar o container e a evolução do modelo sem definir
agora uma plataforma de serving adicional. Lambda e serviços gerenciados de ML
permanecem alternativas a reavaliar com os requisitos reais; uma VM exigiria mais
administração. Não foram contratados serviços nem executado deploy.

## Testes e integração contínua

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

Os testes ficam em `tests/` e cobrem o contrato da API, o carregamento do artefato do
modelo, a integração com a API e a validação do artefato real treinado. A cobertura
de `app/` é medida pelo pytest, com limite mínimo definido em `pyproject.toml`; novos
testes em `tests/` entram automaticamente na suíte.

O [workflow CI](.github/workflows/ci.yml) roda em **push**, **Pull Request** e
disparo manual, com quatro jobs:

| Job | Função |
| --- | --- |
| `Lint e testes` | Instala dependências, verifica compatibilidade, executa Ruff, formatação e pytest |
| `Treinar modelo` | Executa `model.prepare_data` e `model.train_model` (com cache), valida o artefato real e publica o modelo e o relatório como artefatos do run |
| `Airflow (imagem e DAG)` | Valida o Compose do Airflow, constrói a imagem e executa `tests/test_airflow_dag.py` dentro dela |
| `Docker e medição da infraestrutura` | Depende dos dois anteriores: baixa o artefato do modelo, valida os Composes da API e do monitoramento, constrói a imagem, inicia um container, executa o smoke test e mede a latência da infraestrutura |

Cobertura, modelo e medições ficam nos artefatos do run. Não existe deploy no
pipeline.

Para conferir uma API já iniciada:

```bash
python scripts/smoke.py
```

### Branches e Pull Requests

`main` é a branch principal. Cada etapa usa uma branch curta, como
`feat/etapa-2-modelo`, com commits focados (`feat:`, `test:`, `ci:`, `docs:`).
Abra PR para `main`, aguarde os jobs do CI e revise contrato/documentação antes de
incorporar. Preserve o histórico com merge commit ou use a política acordada pelo grupo.

Configuração recomendada no GitHub: proteger `main`, exigir PR e os checks
`Lint e testes`, `Treinar modelo`, `Airflow (imagem e DAG)` e
`Docker e medição da infraestrutura`; exigir
aprovação de um colega quando o grupo tiver revisores disponíveis. Essa proteção é
uma configuração do repositório, não algo aplicado pelo YAML.

## Medição inicial de latência

A metodologia, os resultados observados e suas limitações estão em
[docs/latencia-inicial.md](docs/latencia-inicial.md). Essa medição foi feita na etapa
1, com a resposta provisória (`placeholder-v1`), e avalia somente a fundação
HTTP/container. Ela **não é a baseline oficial do modelo**; a baseline será
estabelecida na etapa 5 com o modelo real.

## Próximas etapas

A etapa 5 otimiza a latência do modelo, compara os resultados e consolida a entrega. Como
subir a stack, gerar requisições e o que precisa ser preservado nas métricas está no
[handoff da etapa 5](docs/monitoramento.md#handoff-para-a-etapa-5). Os handoffs anteriores
continuam em [docs/handoff-etapa-3.md](docs/handoff-etapa-3.md) (etapa 2 → 3) e em
[docs/airflow.md](docs/airflow.md#handoff-para-a-etapa-4) (etapa 3 → 4).

Referências de implementação:
[FastAPI em containers](https://fastapi.tiangolo.com/deployment/docker/) e
[tratamento de erros](https://fastapi.tiangolo.com/tutorial/handling-errors/).
