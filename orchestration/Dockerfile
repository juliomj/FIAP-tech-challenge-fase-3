# Imagem do Airflow com as dependências de treino e o código de model/ e app/.
# Construída a partir da raiz do repositório (ver orchestration/compose.yaml):
#   docker compose -f orchestration/compose.yaml build
ARG AIRFLOW_VERSION=3.3.2
ARG PYTHON_VERSION=3.11
FROM apache/airflow:${AIRFLOW_VERSION}-python${PYTHON_VERSION}

ARG AIRFLOW_VERSION
ARG PYTHON_VERSION

# O arquivo de constraints da versão do Airflow fixa versões compatíveis de pandas,
# numpy, scikit-learn e joblib; repetir apache-airflow evita que o pip o altere.
COPY requirements-train.txt /tmp/requirements-train.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" \
        -r /tmp/requirements-train.txt \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

USER root
RUN mkdir -p /opt/project/data /opt/project/models \
    && chown -R airflow:root /opt/project
USER airflow

# `model/` contém os scripts da etapa 2; `app/` é usado na verificação do artefato
# exportado (o mesmo leitor do .npz usado pela API).
COPY --chown=airflow:root model /opt/project/model
COPY --chown=airflow:root app /opt/project/app

ENV PYTHONPATH=/opt/project
