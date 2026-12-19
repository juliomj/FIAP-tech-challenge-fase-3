"""
### Treinamento do classificador de urgência

Orquestra o treinamento da etapa 2 em cinco tasks. Cada task chama uma etapa de
`model/pipeline.py`, que reutiliza `model/prepare_data.py`, `model/train_model.py`
e `model/export_model.py`.

| Task | O que faz | Saída |
| --- | --- | --- |
| `carregar_dados` | Baixa o dataset (se ausente) e valida o esquema | `data/raw/` |
| `preparar_dados` | Limpeza, filtros e divisão treino/teste | `data/processed/` |
| `treinar_modelo` | Busca em grade com validação cruzada e reajuste | `data/runs/<run_id>/` |
| `avaliar_modelo` | Métricas no teste, baseline e critério mínimo | `metrics.json` da execução |
| `salvar_artefato` | Exporta e verifica o `.npz`, grava metadados e relatório | `models/` |

O artefato só é publicado se o modelo superar o baseline de classe majoritária e
atingir o macro-F1 de urgência mínimo (parâmetro `min_urgency_macro_f1`). A API
carrega o modelo na inicialização: reinicie-a para usar o artefato novo.

Documentação: `docs/airflow.md`.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import Param, dag, get_current_context, task

DEFAULT_ARGS = {
    "owner": "tech-challenge",
    "retries": 0,
    "execution_timeout": timedelta(hours=1),
}


@dag(
    dag_id="treinamento_modelo_urgencia",
    description="Treina, avalia e publica o classificador de urgência de laudos.",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "min_urgency_macro_f1": Param(
            0.70,
            type="number",
            minimum=0,
            maximum=1,
            description="Macro-F1 de urgência mínimo no teste para publicar o artefato.",
        ),
    },
    tags=["tech-challenge", "treinamento"],
    doc_md=__doc__,
)
def treinamento_modelo_urgencia():
    # Os imports de `model` ficam dentro das tasks: o processador de DAGs só
    # precisa do Airflow para interpretar este arquivo.

    @task(retries=2, retry_delay=timedelta(minutes=1))
    def carregar_dados() -> dict:
        from model import pipeline

        return pipeline.load_data()

    @task
    def preparar_dados() -> dict:
        from model import pipeline

        return pipeline.prepare()

    @task
    def treinar_modelo() -> dict:
        from model import pipeline

        return pipeline.train(get_current_context()["run_id"])

    @task
    def avaliar_modelo() -> dict:
        from model import pipeline

        context = get_current_context()
        return pipeline.evaluate_model(
            context["run_id"],
            min_urgency_macro_f1=float(context["params"]["min_urgency_macro_f1"]),
        )

    @task
    def salvar_artefato() -> dict:
        from model import pipeline

        return pipeline.save(get_current_context()["run_id"])

    (
        carregar_dados()
        >> preparar_dados()
        >> treinar_modelo()
        >> avaliar_modelo()
        >> salvar_artefato()
    )


dag_treinamento = treinamento_modelo_urgencia()
