# Modelo de classificação de urgência

Este documento descreve o dataset utilizado, o pré-processamento, o modelo e o
artefato produzidos na etapa 2, além de como treiná-lo e como a API o carrega.

Métricas, matrizes de confusão e limitações medidas **não são copiadas aqui**: são
geradas a cada treino em [`reports/model_report.md`](reports/model_report.md) e
`reports/metrics.json`, que são a fonte única desses números.

> **Orquestração.** Desde a etapa 3, o treinamento também é executado por uma DAG do
> Airflow, que reutiliza os mesmos scripts e publica o artefato no mesmo `models/`.
> Ambiente, DAG e persistência estão em [airflow.md](airflow.md); a seção
> [Treinamento](#treinamento-pipeline-atual) abaixo descreve a execução local.

## Visão geral

```text
Kaggle -> data/raw -> prepare_data -> data/processed -> train_model -> models/ + docs/reports/ -> API
```

| Item | Descrição |
| --- | --- |
| Entrada | Texto bruto de um resumo médico (o dataset está em inglês) |
| Alvo do modelo | `condition_label`, uma de 5 categorias clínicas |
| Saída da API | `urgencia` (`normal`, `atencao`, `urgente`), derivada da categoria prevista |
| Algoritmo | Escolhido automaticamente entre 3 famílias lineares (ver [Modelo](#modelo)) |
| Artefato | `models/urgency_model.npz` |
| Configuração | Todas as constantes em [`model/config.py`](../model/config.py) |

O dataset, a licença e o mapeamento categoria → urgência (com critério e limitações)
estão no [README](../README.md#dataset). O modelo **não** é treinado com rótulos de
urgência: ele prevê a categoria e a urgência é aplicada depois, pelo mapeamento
(`URGENCY_MAP` em `model/config.py`, gravado dentro do artefato).

## Dados

| Diretório | Conteúdo | Origem |
| --- | --- | --- |
| `data/raw/` | `medical_tc_train.csv`, `medical_tc_test.csv`, `medical_tc_labels.csv` | Baixados do Kaggle com `kagglehub` (não exige credenciais); o download é ignorado se os arquivos já existem |
| `data/processed/` | `train_clean.csv`, `test_clean.csv`, `labels.csv`, `rejected.csv` | Gerados por `model.prepare_data` |

`data/` e `models/` são **gerados pelo código em `model/`** e não fazem parte do
repositório: após clonar, só existem depois de executar o treinamento.

`train_clean.csv` e `test_clean.csv` têm as colunas `condition_label`,
`medical_abstract`, `source_row` e `text_clean`. A divisão treino/teste é a oficial
do dataset.

## Pré-processamento

Etapas de `python -m model.prepare_data`:

1. **Download** do dataset para `data/raw/`.
2. **Validação de schema** dos três CSVs: colunas exatas, tipos, nulos, labels de 1
   a 5 e tabela de labels consistente. Falha com `SchemaValidationError`, listando
   todos os problemas encontrados.
3. **Limpeza** (`clean_text`): decodifica HTML, remove acentos, converte para
   minúsculas, remove URLs, e-mails, tags e números puros (mantém termos como `p53`,
   `il-6` e `covid-19`), remove pontuação e normaliza espaços. Os passos estão em
   `CLEANING_STEPS` e são **embutidos no artefato**, de modo que a API aplica a mesma
   limpeza na inferência.
4. **Filtros.** O motivo de cada linha removida é gravado em `rejected.csv`:

   | `reason` | Critério |
   | --- | --- |
   | `too_short` | Menos de 5 tokens após a limpeza |
   | `duplicate` | Mesmo texto limpo e mesmo label |
   | `label_conflict` | Mesmo texto limpo com labels diferentes (todas as ocorrências são removidas) |
   | `train_overlap` | Texto do teste que também está no treino (evita vazamento) |

5. **Saída** em `data/processed/`.

A granularidade de `condition_label` é preservada: o mapeamento para urgência só é
aplicado sobre a previsão do modelo.

### Efeito dos filtros

O conjunto efetivo é menor que o original, principalmente por `label_conflict`
(treino) e `train_overlap` (teste). Valores da execução de referência com o dataset
oficial:

| Conjunto | Original | Removidos | Efetivo |
| --- | ---: | --- | ---: |
| Treino | 11.550 | 4.061 `label_conflict` + 1 `duplicate` | 7.488 |
| Teste | 2.888 | 231 `label_conflict` + 860 `train_overlap` | 1.797 |

Para reproduzir a contagem após um novo pré-processamento:

```bash
python -c "import pandas as pd; r=pd.read_csv('data/processed/rejected.csv'); print(r.groupby(['split','reason']).size())"
```

Por isso a distribuição de classes do conjunto efetivo difere da distribuição do
dataset original apresentada no README. A contagem por classe do teste está no
relatório do modelo; a do treino pode ser obtida em `data/processed/train_clean.csv`.

## Modelo

- **Pipeline:** limpeza → TF-IDF → classificador linear. O TF-IDF usa unigramas e
  bigramas, tf sublinear e stop words em inglês (parâmetros em `TFIDF_PARAMS`). A
  vetorização é uma etapa do pipeline do scikit-learn, treinada junto com o
  classificador, e não uma etapa separada de preparação de dados.
- **Seleção:** busca em grade em 3 famílias (`LogisticRegression`, `ComplementNB` e
  `LinearSVC` calibrado) com validação cruzada estratificada, métrica macro-F1,
  **usando somente o treino**. Os hiperparâmetros testados estão em `SEARCH_SPACE`.
  A família e os parâmetros vencedores são reajustados no treino completo.
- **Avaliação:** o conjunto de teste é usado uma única vez, no modelo escolhido, e
  comparado a um baseline de classe majoritária. São calculadas métricas por classe
  (precision, recall, F1) e matriz de confusão, tanto para `condition_label` quanto
  para `urgencia`. As métricas de urgência medem fidelidade ao mapeamento, não acerto
  clínico.
- **Reprodutibilidade:** `RANDOM_STATE` fixo em `model/config.py`.

### Onde consultar o modelo escolhido

A família e os hiperparâmetros vencedores mudam conforme os dados e a configuração.
Consulte sempre a fonte gerada:

| Informação | Onde |
| --- | --- |
| Família, parâmetros, versão e hash | `models/model_metadata.json` |
| Comparação entre famílias na validação cruzada | [`reports/model_report.md`](reports/model_report.md) |
| Métricas finais e limitações | [`reports/model_report.md`](reports/model_report.md) e `reports/metrics.json` |

Na execução de referência, foi selecionada a família `linear_svc_calibrated`
(versão `linear_svc_calibrated-536adc675fea`).

## Artefato

| Propriedade | Valor |
| --- | --- |
| Diretório padronizado | `models/` |
| Nome e caminho | `models/urgency_model.npz` |
| Formato | NumPy `.npz`, autocontido, lido **sem `pickle`** |
| Metadados | `models/model_metadata.json` |
| Caminho usado pela API | Variável `MODEL_ARTIFACT_PATH` (padrão `models/urgency_model.npz`, relativo à raiz do repositório) |

O caminho padrão é relativo, então nada depende de diretórios específicos da máquina
de quem treinou.

**Conteúdo do `.npz`:** passos de limpeza, vocabulário e IDF do TF-IDF, pesos do
classificador, classes com o mapeamento de urgência e um auto-teste.

**Versão.** `model_version` tem o formato `<família>-<12 primeiros caracteres do
SHA-256>` e muda sempre que o conteúdo do artefato muda. É o valor devolvido pela API
em `versao_modelo`.

**`model_metadata.json`** registra: `model_family`, `best_params`, `n_train`,
`n_test`, `classes`, `label_names`, `urgency_map`, `urgency_levels`, `input`,
`sklearn_version`, `random_state`, `model_version`, `sha256` e `artifact_verification`
(`texts_compared` e `max_abs_diff`).

**Integridade.** Ao final do treino, o artefato é conferido contra o pipeline do
scikit-learn nos textos de teste (`artifact_verification.max_abs_diff` mostra a maior
diferença numérica encontrada). Na inicialização, a API repete a verificação de
integridade e o auto-teste.

**Como saber se um novo artefato foi produzido:** compare `model_version` e `sha256`
em `models/model_metadata.json` antes e depois do treino. Com os mesmos dados e a
mesma configuração, o resultado é o mesmo; qualquer mudança de conteúdo muda a
versão.

## Treinamento (pipeline atual)

Dependências: as de [`requirements-train.txt`](../requirements-train.txt) (`kagglehub`,
`pandas`, `scikit-learn`, `numpy`, `joblib`), incluídas em `requirements-dev.txt`.
Python 3.11.

```bash
python -m pip install -r requirements-dev.txt
python -m model.prepare_data   # baixa, valida, limpa e grava data/processed/
python -m model.train_model    # seleciona, treina, avalia e exporta o modelo
```

Execute a partir da **raiz do repositório**: os caminhos de `model/config.py` são
relativos, a menos que as variáveis `DATA_DIR`, `MODELS_DIR` e `REPORTS_DIR` estejam
definidas (o Airflow as usa para apontar para os volumes). Os dois passos são idempotentes: com os mesmos dados, geram os mesmos
arquivos. O treino não recebe argumentos de linha de comando.

| Saída | Conteúdo |
| --- | --- |
| `models/urgency_model.npz` | Artefato usado pela API |
| `models/model_metadata.json` | Metadados e verificação do artefato |
| `docs/reports/metrics.json` | Métricas de validação cruzada, teste e baseline |
| `docs/reports/model_report.md` | Relatório legível |

**Parâmetros** (todos em `model/config.py`):

| Constante | Efeito |
| --- | --- |
| `RANDOM_STATE` | Semente de CV e dos estimadores |
| `CV_FOLDS`, `CV_SCORING` | Folds e métrica da seleção |
| `TFIDF_PARAMS` | Parâmetros do vetorizador |
| `SEARCH_SPACE` | Grade de hiperparâmetros por família |
| `URGENCY_MAP`, `URGENCY_LEVELS` | Mapeamento e níveis de urgência |
| Constantes de caminho (`PROCESSED_DIR`, `MODELS_DIR`, `REPORTS_DIR` etc.) | Diretórios e nomes de arquivo; as bases podem ser sobrescritas por `DATA_DIR`, `MODELS_DIR` e `REPORTS_DIR` |

Para incluir uma nova família de modelo, adicione a fábrica em `ESTIMATORS`
(`model/train_model.py`) e a grade correspondente em `SEARCH_SPACE`.

O job `model` do CI executa esses mesmos comandos e publica o artefato; ver o
[handoff](handoff-etapa-3.md#git-revisão-e-ci).

As mesmas etapas, separadas como na DAG do Airflow (carregar, preparar, treinar,
avaliar e salvar), podem ser executadas com `python -m model.pipeline all --run-id local`
([`model/pipeline.py`](../model/pipeline.py)). Essa forma acrescenta o critério mínimo de
qualidade e registra `training_run_id` e `trained_at` em `model_metadata.json`.

## Carregamento e uso na API

A API carrega o artefato **uma vez, na inicialização**, e não a cada requisição. A
carga inclui a verificação de integridade e o auto-teste; a disponibilidade do modelo
é refletida em `/ready`. Como não há recarga em execução, um novo artefato só passa a
ser usado depois de reiniciar a API.

| Variável | Padrão | Função |
| --- | --- | --- |
| `MODEL_ARTIFACT_PATH` | `models/urgency_model.npz` | Caminho do artefato |
| `UNRECOGNIZED_TEXT_URGENCY` | `atencao` | Urgência devolvida quando o texto não contém nenhum termo conhecido pelo modelo |

Para executar a API com o modelo treinado:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
curl http://127.0.0.1:8000/ready
```

O contrato de entrada e saída está em [`contrato-api.md`](contrato-api.md). Em
`versao_modelo`, a API devolve a versão do artefato carregado.

## Limitações conhecidas

As limitações do modelo estão em [`reports/model_report.md`](reports/model_report.md)
(urgência sem verdade de campo, domínio de literatura científica, bag-of-words sem
contexto nem negação, entre outras). Além delas:

- O conjunto efetivo de treino e teste é menor que o original por causa dos filtros.
- O dataset está em inglês; textos em outros idiomas tendem a ter poucos termos
  conhecidos e podem cair na urgência de `UNRECOGNIZED_TEXT_URGENCY`.
- O projeto é acadêmico: a saída não deve ser usada para triagem ou decisão clínica.
