# Evidências da etapa 3 (Airflow)

Validação executada em 18/12/2026, seguindo [docs/airflow.md](../../airflow.md), em
Windows 11 com Docker Desktop (12 CPUs e 7,7 GB de memória disponíveis para o Docker),
imagem `laudos-airflow:3.3.2` (Apache Airflow 3.3.2, Python 3.11, scikit-learn 1.9.1).
Os arquivos JSON foram obtidos pela API REST do Airflow (`/api/v2`), que é a mesma
fonte de dados da interface.

| Arquivo | O que mostra |
| --- | --- |
| [`execucao-1-sucesso.json`](execucao-1-sucesso.json) | Primeira execução: as cinco tasks em `success`, durações e o resumo (XCom) de cada uma |
| [`execucao-2-falha-criterio-minimo.json`](execucao-2-falha-criterio-minimo.json) | Execução com `min_urgency_macro_f1 = 0.99`: `avaliar_modelo` em `failed` e `salvar_artefato` em `upstream_failed` |
| [`execucao-2-log-erro.json`](execucao-2-log-erro.json) | Trecho do log da task reprovada (`QualityGateError`) |
| [`execucao-3-apos-reinicio.json`](execucao-3-apos-reinicio.json) | Execução após `docker compose down` e `up`: sucesso e mesma versão do artefato |
| [`api-com-artefato-do-airflow.txt`](api-com-artefato-do-airflow.txt) | API (Compose da raiz) carregando o artefato publicado pela DAG |

## Roteiro e resultados

| Verificação | Resultado |
| --- | --- |
| `docker compose -f orchestration/compose.yaml up -d --build` | `postgres`, `airflow-apiserver`, `airflow-scheduler` e `airflow-dag-processor` em `healthy`; `airflow-init` em `Exited (0)` com banco migrado e usuário `airflow` (Admin) criado |
| Interface | `http://127.0.0.1:8080` respondeu HTTP 200; login pela API (`/auth/token`) com o usuário criado |
| DAG reconhecida | `airflow dags list` mostra `treinamento_modelo_urgencia`; `airflow dags list-import-errors` retorna `No data found` |
| Execução 1 | `success` em 88,6 s: carregar 11,6 s, preparar 6,4 s, treinar 53,6 s, avaliar 3,3 s, salvar 10,4 s |
| Dados | 11.550/2.888 linhas brutas; 7.488/1.797 após os filtros, iguais à execução de referência da etapa 2 |
| Modelo | `linear_svc_calibrated` (`C = 0.5`), macro-F1 de urgência 0,769 contra 0,147 do baseline |
| Artefato | `models/urgency_model.npz` (4,8 MB) e `models/model_metadata.json` com `training_run_id = validacao_etapa3_1`; verificação contra o scikit-learn em 1.797 textos, diferença máxima 4,4e-16 |
| Execução 2 (critério 0,99) | Falhou em `avaliar_modelo` com `macro-F1 de urgência 0.769 abaixo do mínimo 0.990`; o SHA-256 de `models/urgency_model.npz` não mudou |
| Reinicialização | Após `down` e `up`: volumes preservados, histórico das execuções 1 e 2 e seus logs disponíveis, dataset reaproveitado (sem novo download) e artefato intacto |
| Execução 3 | `success` em 86,1 s; `model_version` igual à anterior (`version_changed: false`), confirmando a reprodutibilidade |
| API | `/ready` e `/v1/predict` retornaram `versao_modelo = linear_svc_calibrated-3ad0da1e760c`, lido de `/app/models` montado somente leitura |
| Testes | `pytest` local com o artefato produzido pela DAG em `models/`: 126 aprovados, incluindo `tests/test_real_artifact.py`, e 1 módulo ignorado (testes da DAG, sem Airflow instalado); dentro da imagem do Airflow, `tests/test_airflow_dag.py`: 4 aprovados |

A versão do artefato difere da execução de referência da etapa 2
(`linear_svc_calibrated-536adc675fea`), treinada fora desta imagem. As métricas de
validação cruzada e de teste e as matrizes de confusão são idênticas às de
[`docs/reports/metrics.json`](../../reports/metrics.json); a versão muda porque o hash
cobre os pesos numéricos byte a byte, e pequenas diferenças de ponto flutuante entre
ambientes de treino (sistema operacional e versões de bibliotecas) alteram esses bytes.
Por isso a versão em uso deve ser sempre lida de `models/model_metadata.json` ou de
`/ready`.
