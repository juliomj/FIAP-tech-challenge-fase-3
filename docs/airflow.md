# Airflow: orquestração do treinamento (etapa 3)

Este documento descreve o ambiente Apache Airflow em Docker e a DAG que orquestra o
treinamento do classificador desenvolvido na etapa 2. O dataset, o pré-processamento,
o modelo e o formato do artefato estão em [modelo.md](modelo.md).

## O que foi desenvolvido

| Item | Local |
| --- | --- |
| Docker Compose do Airflow (separado do Compose da API) | [`orchestration/compose.yaml`](../orchestration/compose.yaml) |
| Imagem do Airflow com dependências de treino e o código de `model/` | [`orchestration/Dockerfile`](../orchestration/Dockerfile) |
| Variáveis de ambiente (modelo) | [`orchestration/.env.example`](../orchestration/.env.example) |
| DAG de treinamento | [`orchestration/dags/treinamento_modelo_urgencia.py`](../orchestration/dags/treinamento_modelo_urgencia.py) |
| Etapas do treino como funções independentes | [`model/pipeline.py`](../model/pipeline.py) |
| Testes das etapas e da DAG | [`tests/test_pipeline.py`](../tests/test_pipeline.py), [`tests/test_airflow_dag.py`](../tests/test_airflow_dag.py) |
| Evidências da execução | [`docs/evidencias/etapa-3/`](evidencias/etapa-3/) |

### Decisões técnicas

- **Airflow 3.3.2 com Python 3.11.** Versão estável mais recente da linha 3.3 no
  momento da entrega e mesma versão de Python do restante do projeto. O
  [arquivo de constraints](https://raw.githubusercontent.com/apache/airflow/constraints-3.3.2/constraints-3.11.txt)
  dessa versão fixa `pandas` 3.0.5, `numpy` 2.4.6, `scikit-learn` 1.9.1 e `joblib`
  1.6.0, todas dentro das faixas de [`requirements-train.txt`](../requirements-train.txt).
  Por isso as dependências de treino são instaladas no próprio ambiente do Airflow, sem
  virtualenv separado.
- **LocalExecutor.** As tasks rodam como subprocessos do scheduler. Dispensa Redis e
  workers Celery, que não trazem ganho para uma única DAG executada sob demanda.
- **Imagem própria, com o código copiado.** `model/` e `app/` são copiados para
  `/opt/project` na construção da imagem. A execução não depende de arquivos da máquina
  do desenvolvedor: o dataset é baixado do Kaggle pela própria DAG e o código vem do
  repositório. `app/` é necessário porque o salvamento verifica o `.npz` com o mesmo
  leitor usado pela API (`app/model_artifact.py`).
- **Tasks que reutilizam os scripts da etapa 2.** Conforme o
  [handoff](handoff-etapa-3.md#migração-para-o-airflow), a lógica foi dividida em
  tasks, e não em uma task única que chama os scripts. [`model/pipeline.py`](../model/pipeline.py)
  apenas encadeia as funções já existentes de `prepare_data.py`, `train_model.py` e
  `export_model.py`; nenhum passo de dados, seleção, avaliação ou exportação foi
  reimplementado. `python -m model.prepare_data` e `python -m model.train_model`
  continuam funcionando e produzem o mesmo resultado.
- **Estado entre tasks em disco.** Tasks não compartilham memória. O pipeline treinado
  é gravado com `joblib` em `data/runs/<run_id>/` e lido pelas tasks seguintes, com a
  mesma imagem e a mesma versão do scikit-learn. A pasta da execução é apagada quando o
  artefato é salvo. O artefato publicado para a API continua sendo o `.npz`, sem pickle.
- **Vetorização dentro do treino.** O TF-IDF é um passo do pipeline do scikit-learn,
  treinado junto com o classificador e exportado no mesmo artefato; separá-lo exigiria
  alterar o formato do artefato (ver [handoff](handoff-etapa-3.md#migração-para-o-airflow)).
- **Critério mínimo antes de publicar.** A avaliação falha (e o artefato não é
  substituído) se o macro-F1 não superar o baseline de classe majoritária, em
  `condition_label` e em urgência, ou se o macro-F1 de urgência ficar abaixo do
  parâmetro `min_urgency_macro_f1` (padrão 0,70; a execução de referência obteve
  cerca de 0,77).
- **Caminhos por variável de ambiente.** `model/config.py` lê `DATA_DIR`, `MODELS_DIR`
  e `REPORTS_DIR`; sem elas, os caminhos continuam relativos à raiz do repositório.
- **Diretório de modelos compartilhado com a API.** O diretório `models/` do
  repositório é montado no Airflow e no Compose da API. O artefato produzido pela DAG
  fica no mesmo lugar em que a API local, o `Dockerfile` da API e os testes já o
  procuram.
- **Dependências separadas.** `requirements.txt` passou a conter só a execução da API;
  o treino está em `requirements-train.txt`. `requirements-dev.txt` inclui os dois.

## Arquitetura do ambiente

```mermaid
flowchart LR
    U[Navegador] -->|127.0.0.1:8080| API[airflow-apiserver\ninterface e API REST]
    API --> PG[(postgres\nmetadados)]
    SCH[airflow-scheduler\nLocalExecutor: executa as tasks] --> PG
    DP[airflow-dag-processor\nlê orchestration/dags] --> PG
    SCH -->|execution API| API
    SCH --> D[(volume training-data\n/opt/project/data)]
    SCH --> M[[models/ do repositório\n/opt/project/models]]
    M -->|./models:/app/models:ro| APP[API de laudos\ncompose.yaml da raiz]
    K[Kaggle] -->|download| SCH
```

| Serviço | Função |
| --- | --- |
| `postgres` | Banco de metadados do Airflow (PostgreSQL 16) |
| `airflow-init` | Executa uma vez: cria diretórios, ajusta permissões, migra o banco e cria o usuário administrador |
| `airflow-apiserver` | Interface web e API REST (substitui o webserver no Airflow 3) |
| `airflow-scheduler` | Agenda e, com LocalExecutor, executa as tasks |
| `airflow-dag-processor` | Interpreta os arquivos de DAG (serviço separado no Airflow 3) |

O triggerer não foi incluído porque a DAG não usa operadores deferíveis.

## Pré-requisitos

- Docker Desktop/Engine com containers Linux e Docker Compose v2.
- Cerca de 4 GB de memória para o Docker e acesso à internet (imagens e dataset).
- Porta 8080 livre em `127.0.0.1` (configurável).

## Configuração

Todas as variáveis são opcionais; sem `orchestration/.env`, o Compose usa os valores
padrão de desenvolvimento. Para alterá-las:

```bash
cp orchestration/.env.example orchestration/.env
```

| Variável | Padrão | Função |
| --- | --- | --- |
| `AIRFLOW_UID` | `50000` | UID dos processos do Airflow. **No Linux**, use `id -u` para que `models/` continue gravável pelo host |
| `AIRFLOW_PORT` | `8080` | Porta publicada em `127.0.0.1` |
| `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` | `airflow` / `airflow` | Usuário administrador da interface |
| `POSTGRES_PASSWORD` | `airflow` | Senha do banco de metadados |
| `AIRFLOW_JWT_SECRET` | segredo de desenvolvimento | Segredo dos tokens internos, igual em todos os serviços |
| `AIRFLOW_FERNET_KEY` | vazio | Chave de criptografia de conexões e variáveis (comando para gerar no `.env.example`) |
| `MODELS_HOST_DIR` | `../models` | Diretório do host onde o modelo é publicado, relativo a `orchestration/` |

Variáveis definidas pelo Compose dentro dos containers:

| Variável | Valor | Uso |
| --- | --- | --- |
| `DATA_DIR` | `/opt/project/data` | Dataset bruto, processado e pastas das execuções |
| `MODELS_DIR` | `/opt/project/models` | Artefato e metadados publicados |
| `REPORTS_DIR` | `/opt/project/models/reports` | Relatório e métricas da última execução |
| `PYTHONPATH` | `/opt/project` | Torna `model` e `app` importáveis pelas tasks (definida na imagem) |
| `AIRFLOW__CORE__EXECUTOR` | `LocalExecutor` | Executor |
| `AIRFLOW__CORE__LOAD_EXAMPLES` | `false` | Sem DAGs de exemplo |
| `AIRFLOW__DAG_PROCESSOR__REFRESH_INTERVAL` | `30` | Segundos para detectar arquivos de DAG novos |

Os valores padrão são apenas para uso local. A interface é publicada somente em
`127.0.0.1`.

## Subir e encerrar o ambiente

Todos os comandos são executados a partir da **raiz do repositório**.

```bash
docker compose -f orchestration/compose.yaml up -d --build
docker compose -f orchestration/compose.yaml ps
```

A primeira inicialização constrói a imagem e leva alguns minutos. O ambiente está
pronto quando `airflow-apiserver`, `airflow-scheduler` e `airflow-dag-processor`
aparecem como `healthy` e `airflow-init` como `Exited (0)`.

| Recurso | Endereço |
| --- | --- |
| Interface do Airflow | <http://127.0.0.1:8080> (usuário e senha `airflow`) |
| API REST do Airflow | <http://127.0.0.1:8080/api/v2> |
| Saúde | <http://127.0.0.1:8080/api/v2/monitor/health> |

Encerrar mantendo os dados (banco, logs, dataset e modelos):

```bash
docker compose -f orchestration/compose.yaml down
```

Encerrar e apagar os volumes (banco de metadados, logs e dataset baixado; o
diretório `models/` do host é preservado):

```bash
docker compose -f orchestration/compose.yaml down -v
```

Após alterar código em `model/` ou `app/`, reconstrua a imagem com
`up -d --build`. Alterações em `orchestration/dags/` são detectadas sem rebuild.

## A DAG `treinamento_modelo_urgencia`

```text
carregar_dados -> preparar_dados -> treinar_modelo -> avaliar_modelo -> salvar_artefato
```

| Task | Função em `model/pipeline.py` | Reutiliza | Saída |
| --- | --- | --- | --- |
| `carregar_dados` | `load_data` | `download_dataset`, `load_raw` (validação de esquema) | `data/raw/` |
| `preparar_dados` | `prepare` | `prepare_data`, `save_processed` | `data/processed/` |
| `treinar_modelo` | `train` | `load_processed`, `select_model` | `data/runs/<run_id>/pipeline.joblib` e `cv_table.json` |
| `avaliar_modelo` | `evaluate_model` | `compute_metrics` (`evaluate`, `baseline_metrics`) e critério mínimo | `data/runs/<run_id>/metrics.json` |
| `salvar_artefato` | `save` | `build_metadata`, `build_report`, `save_artifacts` (`export_artifact`, `verify_artifact`) | `models/urgency_model.npz`, `models/model_metadata.json`, `models/reports/` |

- **Agendamento:** `schedule=None`; a DAG é executada sob demanda, porque o dataset é
  estático. `max_active_runs=1` impede duas execuções gravando o mesmo artefato.
- **Parâmetro:** `min_urgency_macro_f1` (número entre 0 e 1, padrão `0.70`), editável
  no formulário de disparo da interface.
- **Retentativas:** `carregar_dados` tenta novamente até 2 vezes (falhas de rede no
  download). As demais tasks falham na primeira tentativa: seus erros são
  determinísticos e devem ser investigados.
- **Erros:** qualquer exceção (esquema inválido, arquivos ausentes, modelo reprovado
  no critério mínimo, artefato que diverge do scikit-learn) marca a task como `failed`
  e as seguintes como `upstream_failed`; o artefato anterior em `models/` não é
  alterado. Cada task tem `execution_timeout` de 1 hora.
- **Retorno das tasks:** cada task devolve um resumo em JSON, visível na aba **XCom**
  da task (contagens de linhas, família vencedora, métricas, versão publicada).
- **Idempotência:** o download é ignorado se os arquivos já existem no volume; com
  os mesmos dados e a mesma configuração, o artefato tem a mesma versão.

### Executar pela interface

1. Abrir <http://127.0.0.1:8080> e entrar com `airflow` / `airflow`.
2. Em **Dags**, abrir `treinamento_modelo_urgencia`.
3. Clicar em **Trigger**, ajustar `min_urgency_macro_f1` se necessário e confirmar.
4. Acompanhar as tasks na visão **Grid**; os logs de cada task ficam na aba **Logs**.

### Executar pela linha de comando ou API REST

```bash
docker compose -f orchestration/compose.yaml exec airflow-scheduler \
  airflow dags trigger treinamento_modelo_urgencia
```

Pela API REST (Airflow 3 exige um token):

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8080/auth/token \
  -H 'Content-Type: application/json' \
  -d '{"username":"airflow","password":"airflow"}' \
  | python -c "import json,sys; print(json.load(sys.stdin)['access_token'])")

curl -s -X POST http://127.0.0.1:8080/api/v2/dags/treinamento_modelo_urgencia/dagRuns \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"logical_date": null, "conf": {"min_urgency_macro_f1": 0.7}}'
```

### Executar novamente o treinamento

Basta disparar a DAG outra vez. O dataset já baixado é reutilizado; para forçar um
novo download, apague o volume de dados (`docker volume rm laudos-airflow_training-data`
com o ambiente parado). Em caso de falha, corrija a causa e dispare uma nova execução:
as tasks dependem dos arquivos gravados pelas anteriores na mesma execução, e
`salvar_artefato` apaga a pasta da execução ao terminar.

### Executar as mesmas etapas sem Airflow

As etapas também podem ser executadas localmente, na raiz do repositório, com as
dependências de `requirements-dev.txt`:

```bash
python -m model.pipeline all --run-id local --min-urgency-macro-f1 0.7
python -m model.pipeline treinar --run-id local   # uma etapa por vez
```

Sem as variáveis de ambiente, os caminhos são os do repositório (`data/`, `models/` e
`docs/reports/`).

## Persistência e localização dos artefatos

| Dado | Dentro dos containers | Onde fica | Sobrevive a `down` | Sobrevive a `down -v` |
| --- | --- | --- | --- | --- |
| Modelo publicado | `/opt/project/models/urgency_model.npz` | `models/` do repositório (bind mount) | Sim | Sim |
| Metadados do modelo | `/opt/project/models/model_metadata.json` | `models/` | Sim | Sim |
| Relatório e métricas da última execução | `/opt/project/models/reports/` | `models/reports/` | Sim | Sim |
| Dataset bruto e processado | `/opt/project/data/raw`, `/opt/project/data/processed` | volume `laudos-airflow_training-data` | Sim | Não |
| Arquivos intermediários de uma execução | `/opt/project/data/runs/<run_id>/` | volume `laudos-airflow_training-data` | Sim | Não |
| Logs das tasks | `/opt/airflow/logs` | volume `laudos-airflow_airflow-logs` | Sim | Não |
| Metadados do Airflow (execuções, usuários) | PostgreSQL | volume `laudos-airflow_postgres-db` | Sim | Não |

`models/` e `data/` continuam fora do versionamento. O relatório versionado em
[`docs/reports/`](reports/model_report.md) é o da execução de referência da etapa 2 e
só muda quando o treino é executado localmente; o relatório de cada execução do
Airflow fica em `models/reports/`, ao lado do artefato que descreve.

**Como identificar um novo artefato:** o resumo de `salvar_artefato` (XCom) traz
`model_version`, `previous_model_version` e `version_changed`. Em
`models/model_metadata.json`, `training_run_id` e `trained_at` identificam a execução
que produziu o artefato, e `model_version`/`sha256` mudam sempre que o conteúdo muda.

## Uso do artefato pela API

O Compose da API ([`compose.yaml`](../compose.yaml) na raiz) monta `./models` em
`/app/models` somente leitura, então a API em Docker usa o artefato publicado pela DAG:

```bash
docker compose up -d --build      # na raiz; o build também exige models/urgency_model.npz
docker compose restart api        # depois de uma nova execução da DAG
curl http://127.0.0.1:8000/ready  # versao_modelo deve ser igual a model_version
```

A API carrega o modelo só na inicialização: depois de uma nova execução da DAG,
reinicie-a. Localmente, `python -m uvicorn app.main:app` lê o mesmo
`models/urgency_model.npz` por padrão (`MODEL_ARTIFACT_PATH`).

## Validação

| Verificação | Como |
| --- | --- |
| Testes das etapas (dados sintéticos, sem download) | `python -m pytest tests/test_pipeline.py` |
| Estrutura da DAG (dentro da imagem do Airflow) | comando abaixo; também executado pelo job `Airflow (imagem e DAG)` do CI |
| Serviços saudáveis | `docker compose -f orchestration/compose.yaml ps` |
| DAG reconhecida e sem erros de importação | `docker compose -f orchestration/compose.yaml exec airflow-scheduler airflow dags list-import-errors` |
| Execução completa | Disparar a DAG e conferir as cinco tasks em `success` |
| Artefato gerado | `models/urgency_model.npz` e `training_run_id` em `models/model_metadata.json` |
| Persistência | `down`, `up -d` e conferir artefato, histórico de execuções e logs |
| Artefato utilizável pela API | `curl http://127.0.0.1:8000/ready` após subir a API |

```bash
docker compose -f orchestration/compose.yaml build airflow-scheduler
docker run --rm -v "$PWD:/repo:ro" -w /repo --entrypoint bash laudos-airflow:3.3.2 \
  -c "pip install -q --user pytest==9.2.0 && python -m pytest tests/test_airflow_dag.py --noconftest -o addopts='' -p no:cacheprovider"
```

No Windows com Git Bash, prefixe o `docker run` com `MSYS_NO_PATHCONV=1` e use
`$(pwd -W)` no lugar de `$PWD`.

As evidências da validação feita nesta etapa estão em
[`docs/evidencias/etapa-3/`](evidencias/etapa-3/README.md).

## Limitações e pendências

- **Execução sob demanda.** Não há agendamento periódico nem gatilho por chegada de
  dados; o dataset é estático. Para agendar, altere `schedule` na DAG.
- **Sem histórico de artefatos.** Cada execução bem-sucedida substitui o artefato em
  `models/`; versões anteriores não são guardadas. Para rollback, use o artefato do
  CI ou treine novamente a partir do commit desejado.
- **Recarga da API.** O artefato novo só é usado após reiniciar a API.
- **Configuração de desenvolvimento.** Senhas, segredo JWT e ausência de Fernet key
  são adequados apenas para uso local; o Airflow não faz parte da arquitetura de
  nuvem proposta no README.
- **Linux e permissões.** Com bind mount, `AIRFLOW_UID` precisa corresponder ao
  usuário do host (`id -u`); o `airflow-init` ajusta o dono de `models/`.
- **Recursos.** O treino usa todos os núcleos disponíveis na busca em grade
  (`n_jobs=-1`). Com pouca memória para o Docker, a task de treino pode ser encerrada
  pelo sistema.
- **Execuções com falha deixam a pasta da execução.** `data/runs/<run_id>/` só é
  apagada quando o artefato é salvo; em uma falha, ela fica no volume para diagnóstico
  (por exemplo, `metrics.json` de um modelo reprovado) e não é limpa automaticamente.
- **Arquivos intermediários com pickle.** `pipeline.joblib` só deve ser lido pelas
  tasks da mesma imagem; não é um formato de distribuição.

## Handoff para a etapa 4

- **Iniciar/encerrar o Airflow:** `docker compose -f orchestration/compose.yaml up -d --build`
  e `docker compose -f orchestration/compose.yaml down`.
- **Executar a DAG:** interface em <http://127.0.0.1:8080> ou
  `airflow dags trigger treinamento_modelo_urgencia` no container do scheduler.
- **Localizar o modelo:** `models/urgency_model.npz` e `models/model_metadata.json` na
  raiz do repositório (no host), `/opt/project/models` nos containers do Airflow.
- **Acessar o artefato pela aplicação:** monte `./models` em `/app/models` (somente
  leitura), como já faz o `compose.yaml` da raiz, ou aponte `MODEL_ARTIFACT_PATH`.
- **Executar a API com o modelo existente:** `docker compose up -d --build` na raiz;
  após um novo treino, `docker compose restart api`.
- **Preservar:** o diretório `models/` do host (modelo publicado) e, para manter
  histórico do Airflow e o dataset baixado, os volumes `laudos-airflow_postgres-db`,
  `laudos-airflow_airflow-logs` e `laudos-airflow_training-data`.
- O Compose de monitoramento da etapa 4 deve ser separado do Compose do Airflow; o
  ponto de contato entre os dois é apenas o diretório `models/`.
