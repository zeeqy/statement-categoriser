"""Hybrid: rules first, ML model second, LLM only for rows the model is unsure about."""

import numpy as np
import pandas as pd


def combine(
    rule_hits: list[str | None],
    model_labels: list[str],
    model_conf: np.ndarray,
    llm_labels: list[str] | None,
    threshold: float,
):
    """Pure routing logic, so evaluation can sweep thresholds without re-calling the LLM.

    Returns (labels, source) where source is 'rules' | 'model' | 'llm' per row.
    If llm_labels is None, low-confidence rows keep the model's guess.
    """
    labels, source = [], []
    for i, hit in enumerate(rule_hits):
        if hit is not None:
            labels.append(hit)
            source.append("rules")
        elif model_conf[i] >= threshold or llm_labels is None:
            labels.append(model_labels[i])
            source.append("model")
        else:
            labels.append(llm_labels[i])
            source.append("llm")
    return labels, source


class HybridCategoriser:
    name = "hybrid"

    def __init__(self, rules, model, llm=None, threshold: float = 0.8) -> None:
        self.rules, self.model, self.llm, self.threshold = rules, model, llm, threshold

    def fit(self, df: pd.DataFrame, y) -> "HybridCategoriser":
        self.model.fit(df, y)
        return self

    def predict_with_source(self, df: pd.DataFrame):
        hits = self.rules.match(df)
        m_lab, m_conf = self.model.predict_with_conf(df)
        llm_labels = None
        if self.llm is not None:
            need = [i for i, h in enumerate(hits) if h is None and m_conf[i] < self.threshold]
            llm_labels = list(m_lab)
            if need:
                for i, lab in zip(need, self.llm.predict(df.iloc[need]), strict=True):
                    llm_labels[i] = lab
        return combine(hits, m_lab, m_conf, llm_labels, self.threshold)

    def predict(self, df: pd.DataFrame) -> list[str]:
        return self.predict_with_source(df)[0]
