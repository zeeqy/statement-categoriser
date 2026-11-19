"""Build the production categoriser (rules -> TF-IDF -> optional LLM) used by the API and demo.

Trained at startup on synthetic data (a few seconds), so no model files are stored in git.
LLM_BACKEND: off (default) | ollama (free, local) | anthropic (paid, needs ANTHROPIC_API_KEY).
"""

import os

import pandas as pd

from statements.categorise.data import build_dataset
from statements.categorise.hybrid import HybridCategoriser
from statements.categorise.models import TfidfCategoriser
from statements.categorise.rules import RulesCategoriser

# picked on unseen-merchant validation (reports/results.md): send the model's unsure rows on
DEFAULT_THRESHOLD = 0.95


def make_llm(backend: str | None = None):
    backend = (backend or os.getenv("LLM_BACKEND", "off")).lower()
    if backend == "off":
        return None
    from statements.categorise.llm import AnthropicBackend, LLMCategoriser, OllamaBackend

    if backend == "ollama":
        return LLMCategoriser(OllamaBackend())
    if backend == "anthropic":
        return LLMCategoriser(AnthropicBackend())
    raise ValueError(f"Unknown LLM_BACKEND {backend!r} (use off, ollama or anthropic)")


def build_categoriser(llm=None, personas: int = 3, threshold: float = DEFAULT_THRESHOLD):
    train = build_dataset(personas=personas)
    return HybridCategoriser(RulesCategoriser(), TfidfCategoriser(), llm, threshold).fit(
        train, train.category
    )


def categorise(model: HybridCategoriser, df: pd.DataFrame) -> pd.DataFrame:
    """Add `category` and `source` (rules | model | llm) columns."""
    labels, source = model.predict_with_source(df.reset_index(drop=True))
    return df.reset_index(drop=True).assign(category=labels, source=source)
