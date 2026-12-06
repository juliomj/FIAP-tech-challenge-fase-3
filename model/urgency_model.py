from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from model.config import URGENCY_LEVELS, URGENCY_MAP


def _as_list(texts) -> list[str]:
    if isinstance(texts, str):
        return [texts]
    return list(texts)


class UrgencyClassifier:
    """Pipeline de texto bruto -> `condition_label` -> `urgencia` (uso no treino/avaliação).

    O pipeline interno (limpeza + TF-IDF + classificador) prevê a categoria
    clínica. A urgência é derivada depois, aplicando `urgency_map` ao label
    previsto. As probabilidades de urgência são a soma das probabilidades dos
    labels mapeados para cada nível e são informativas: a decisão de urgência
    sempre vem do label previsto.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        label_names: dict[int, str],
        urgency_map: dict[int, str] | None = None,
        urgency_levels: tuple[str, ...] | None = None,
    ):
        self.pipeline = pipeline
        self.label_names = {int(k): v for k, v in label_names.items()}
        self.urgency_map = {int(k): v for k, v in (urgency_map or URGENCY_MAP).items()}
        self.urgency_levels = tuple(urgency_levels or URGENCY_LEVELS)

        unmapped = {int(c) for c in self.classes_} - set(self.urgency_map)
        if unmapped:
            raise ValueError(f"labels sem urgência definida: {sorted(unmapped)}")
        unknown = set(self.urgency_map.values()) - set(self.urgency_levels)
        if unknown:
            raise ValueError(f"níveis de urgência desconhecidos: {sorted(unknown)}")

    @property
    def classes_(self):
        return self.pipeline.classes_

    def predict_label(self, texts) -> list[int]:
        return [int(v) for v in self.pipeline.predict(_as_list(texts))]

    def predict_label_proba(self, texts) -> pd.DataFrame:
        proba = self.pipeline.predict_proba(_as_list(texts))
        return pd.DataFrame(proba, columns=[int(c) for c in self.classes_])

    def map_urgency(self, labels) -> list[str]:
        return [self.urgency_map[int(label)] for label in labels]

    def predict_urgency(self, texts) -> list[str]:
        return self.map_urgency(self.predict_label(texts))

    def predict_urgency_proba(self, texts) -> pd.DataFrame:
        label_proba = self.predict_label_proba(texts)
        return pd.DataFrame(
            {
                level: label_proba[
                    [c for c in label_proba.columns if self.urgency_map[c] == level]
                ].sum(axis=1)
                for level in self.urgency_levels
            }
        )

    def predict(self, texts) -> list[dict]:
        label_proba = self.predict_label_proba(texts)
        urgency_proba = self.predict_urgency_proba(texts)
        labels = [int(c) for c in label_proba.idxmax(axis=1)]
        urgencies = self.map_urgency(labels)

        return [
            {
                "condition_label": label,
                "condition_name": self.label_names[label],
                "urgencia": urgency,
                "label_probabilities": {
                    self.label_names[c]: float(label_proba.at[i, c]) for c in label_proba.columns
                },
                "urgency_probabilities": {
                    lvl: float(urgency_proba.at[i, lvl]) for lvl in self.urgency_levels
                },
            }
            for i, (label, urgency) in enumerate(zip(labels, urgencies, strict=False))
        ]
