# Handoff para a etapa 3

> **Etapa 3 concluída.** A orquestração com Airflow está documentada em
> [airflow.md](airflow.md), que também contém o handoff para a etapa 4. As pendências
> abaixo sobre `requirements.txt` e caminhos relativos foram resolvidas na etapa 3:
> as dependências de treino estão em `requirements-train.txt` e os diretórios base
> podem ser definidos por `DATA_DIR`, `MODELS_DIR` e `REPORTS_DIR`. O restante deste
> documento registra o estado ao final da etapa 2.

A etapa 2 entrega um modelo treinado e integrado à API. A etapa 3 deve **migrar a
pipeline de treinamento, hoje em scripts, para tasks do Airflow**. Este documento
reúne o que é necessário para começar. Detalhes do dataset, do pré-processamento e
do artefato estão em [modelo.md](modelo.md).

## Ponto de partida

1. Clonar o repositório e seguir a instalação do README (Python 3.11).
2. Executar `python -m pytest` e as verificações Ruff.
3. Gerar o modelo, a partir da raiz do repositório:

   ```bash
   python -m model.prepare_data
   python -m model.train_model
   ```

   `data/` e `models/` não existem após o clone: são gerados por esses comandos.
   Confirmar que `models/urgency_model.npz` e `models/model_metadata.json` foram
   criados.
4. Iniciar `python -m uvicorn app.main:app --reload`, abrir `/docs` e conferir `/ready`.
5. Ler [modelo.md](modelo.md), [o contrato](contrato-api.md) e o
   [relatório do modelo](reports/model_report.md).
6. Criar uma branch a partir de `main`, por exemplo `feat/etapa-3-airflow`.

## Responsabilidades dos módulos

| Local | Responsabilidade |
| --- | --- |
| `model/config.py` | Constantes de dados, pré-processamento, seleção e caminhos |
| `model/prepare_data.py` | Download, validação, limpeza e filtros; grava `data/processed/` |
| `model/train_model.py` | Seleção, avaliação, relatório e gravação das saídas |
| `model/export_model.py` | Exporta o pipeline para `.npz` e verifica o artefato contra o scikit-learn |
| `model/urgency_model.py` | Classe `UrgencyClassifier`, usada na avaliação |
| `app/model_artifact.py` | Leitura e verificação do artefato `.npz` na API |
| `app/settings.py` | Variáveis `MODEL_ARTIFACT_PATH` e `UNRECOGNIZED_TEXT_URGENCY` |
| `app/schemas.py` | Contrato e enum `Urgencia` |
| `data/` e `models/` | Gerados pelo treino; não versionados |
| `docs/reports/` | Relatório e métricas gerados pelo treino |
| `.github/workflows/ci.yml` | Lint e testes, treino do modelo, container e medição |
| `requirements.txt` | Dependências de execução **e** de treino, misturadas |

## Treinamento atual

- **Execução:** `python -m model.prepare_data` e depois `python -m model.train_model`,
  sempre na raiz do repositório (os caminhos de `model/config.py` são relativos).
- **Parâmetros:** não há argumentos de linha de comando; tudo está em
  `model/config.py` (semente, folds, métrica, TF-IDF, grades, mapeamento e caminhos).
- **Entrada e saída:** `data/raw/` → `data/processed/` → `models/` e `docs/reports/`
  (formatos em [modelo.md](modelo.md)).
- **Dependências de treino:** `kagglehub`, `pandas`, `scikit-learn`, `numpy` e `joblib`.
  O download do Kaggle não exige credenciais.
- **Avaliação:** não há comando separado. `train_model` avalia o modelo escolhido no
  conjunto de teste, usado uma única vez, e grava os resultados em `docs/reports/`.
- **Como saber se há um novo artefato:** comparar `model_version` e `sha256` em
  `models/model_metadata.json` antes e depois do treino.
- **Mapeamento e limitações:** [README](../README.md#dataset) e
  [relatório](reports/model_report.md).

## Migração para o Airflow

A decisão da etapa 2 é **migrar a lógica para tasks**, e não criar uma DAG única que
chame os scripts como estão. Os scripts foram escritos sem DVC ou outros frameworks
justamente para facilitar essa migração, e a configuração fica centralizada em
`model/config.py` por portabilidade.

Mapeamento sugerido para as tarefas pedidas na proposta da etapa 3:

| Tarefa | Lógica atual | Observações |
| --- | --- | --- |
| Carregar dados | Download e validação de schema em `prepare_data` | Leitura de `data/raw/` |
| Preparar dados | Limpeza, filtros e gravação em `data/processed/` | `rejected.csv` registra cada linha removida |
| Treinar | `select_model` | Inclui a busca em grade e o reajuste do modelo vencedor |
| Avaliar | `evaluate`, `baseline_metrics` e `build_report` | Usa o teste uma única vez |
| Salvar artefato | `save_artifacts` | Exporta o `.npz`, verifica e grava metadados e relatórios |

Pontos de atenção:

1. **A vetorização não é uma etapa separada.** O `TfidfVectorizer` e a função de
   limpeza (`clean_texts`) são passos do pipeline do scikit-learn, treinados e
   exportados juntos. Separar a vetorização em uma task própria exigiria alterar o
   pipeline e `export_model.py`, que grava vocabulário e IDF no artefato. A
   recomendação é manter a vetorização dentro da task de treino.
2. **Seleção e treino são uma etapa só.** `select_model` já devolve o pipeline
   vencedor reajustado. Separá-los exige passar os parâmetros escolhidos entre tasks.
3. **Tasks não compartilham memória.** O pipeline treinado precisa ser persistido
   entre treinar, avaliar e salvar. O pipeline referencia `clean_texts` de
   `model.prepare_data`, então qualquer serialização intermediária (por exemplo, com
   `joblib`) exige o pacote `model` importável e a mesma versão do scikit-learn em
   todas as tasks. O artefato final em `.npz` não usa `pickle`.
4. **Caminhos relativos.** As constantes de caminho são relativas ao diretório de
   execução. No Airflow, parametrizar o diretório base (por exemplo, por variável de
   ambiente) e apontá-lo para os volumes compartilhados.
5. **Configuração compartilhada.** `URGENCY_LEVELS = ("normal", "atencao", "urgente")`
   está duplicado em `model/config.py` e no enum `Urgencia` de `app/schemas.py`. Isso
   foi mantido de propósito, porque o Airflow não terá acesso ao código da API. Para
   eliminar a duplicação, seria necessária uma camada de configuração própria,
   separada da API e do Airflow, consultada pelos dois, e que concentre todas as
   configurações compartilhadas.
6. **Dependências.** `requirements.txt` mistura execução da API e treino, e as
   dependências de treino têm faixas de versão (`pandas>=3,<4`, `numpy>=2,<3`, entre
   outras) em vez de versões fixadas. A separação foi deixada para a migração.
   Conferir a compatibilidade dessas faixas com o arquivo de constraints da versão do
   Airflow escolhida.
7. **A API só carrega o artefato na inicialização.** Um artefato novo só é usado após
   reiniciar a API. O caminho em tempo de execução é controlado por
   `MODEL_ARTIFACT_PATH`; o volume de modelos precisa ser acessível à API.

## Git, revisão e CI

```bash
git switch main
git pull --ff-only
git switch -c feat/etapa-3-airflow
```

Criar commits pequenos e abrir PR para `main`. Validar os jobs do CI, revisar
alterações do contrato e só então incorporar. O template de PR está em
`.github/pull_request_template.md`.

O workflow tem três jobs:

| Job | O que faz | Depende da pipeline atual? |
| --- | --- | --- |
| `Lint e testes` (`quality`) | Instala dependências, `pip check`, Ruff e `pytest` | Não precisa do modelo treinado |
| `Treinar modelo` (`model`) | Executa `model.prepare_data` e `model.train_model`, valida o artefato real com `tests/test_real_artifact.py` e publica os artefatos `model-artifact` e `model-report` | **Sim** |
| `Docker e medição da infraestrutura` (`docker`) | Baixa `model-artifact` para `models/`, constrói a imagem, executa o container e roda `scripts/smoke.py` e `scripts/benchmark.py` | Indiretamente: precisa do artefato em `models/` |

Ao remover a lógica dos scripts em `model/`, será preciso:

- **Manter o artefato disponível ao job `docker`** de outra forma, e ajustar o job
  `model`, que hoje chama os dois módulos e usa
  `hashFiles('model/**/*.py', 'requirements*.txt')` como chave do cache do modelo.
- **Ajustar para onde os testes apontam** (`tests/test_real_artifact.py` e os demais
  testes do modelo) se os módulos ou caminhos mudarem.
- Observar que o cache do dataset (`data/raw`) usa a chave manual
  `dataset-medical-abstracts-v1`.

A proteção de branch é externa ao código: em Settings → Branches ou Rules →
Rulesets, exigir PR e os checks do CI, impedir force push em `main` e estabelecer
revisão entre os integrantes. Conferir a política existente antes de modificá-la.

## Pendências conhecidas

- `requirements.txt` com dependências de API e de treino misturadas (ver acima).
- `URGENCY_LEVELS` duplicado entre `model/config.py` e `app/schemas.py`.
- Seção "Contrato da API" do README resumida; o contrato vigente está em
  [contrato-api.md](contrato-api.md).

## Escopo que permanece nas próximas etapas

- **Etapa 3:** ambiente Airflow, DAG de treinamento e persistência do artefato em
  volume compartilhado acessível à API.
- **Etapa 4:** instrumentação e observabilidade (Prometheus e Grafana).
- **Etapa 5:** baseline oficial de latência do modelo real, otimização, benchmark e
  consolidação do README. As medições de `placeholder-v1` (etapa 1) avaliam somente
  a fundação HTTP/container e não servem como baseline.

Autenticação, implantação em nuvem e validação clínica não fazem parte do escopo
atual. O mapeamento de urgência é uma regra do projeto, sem validação clínica, e o
modelo não deve ser usado para decisão clínica.
