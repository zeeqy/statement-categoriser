"""Zero-shot LLM categoriser.

Backends:
- ollama (default, free): a small local model through Ollama's REST API
- anthropic (optional, paid, off by default): Claude Haiku 5.5 via the official SDK.
  Install with `uv sync --extra claude` and set ANTHROPIC_API_KEY.
Cost per 1,000 rows is measured from real token usage when a backend reports it; for the
Claude backend without a key we estimate tokens (chars / 4) and label it as an estimate.
"""

import json
import os
import time
from dataclasses import dataclass, field

import httpx
import numpy as np
import pandas as pd

from statements import CATEGORIES

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": CATEGORIES}},
    "required": ["category"],
}
HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_PRICE_PER_MTOK = (0.10, 0.50)  # input, output USD (Anthropic pricing, Nov 2026)

SYSTEM = (
    "You categorise Malaysian bank transactions. Reply with JSON only: "
    '{"category": "<one of the allowed categories>"}.\n'
    "Allowed categories:\n"
    "food: restaurants, cafes, food delivery (GrabFood, Foodpanda)\n"
    "groceries: supermarkets and convenience stores (99 Speedmart, Mydin, Lotus's)\n"
    "transport: fuel, e-hailing rides, tolls, parking, public transport\n"
    "shopping: online and retail shopping (Shopee, Lazada, clothes, hardware)\n"
    "bills: utilities, phone, internet, insurance\n"
    "transfers: DuitNow/IBG transfers to or from people, e-wallet top-ups (TNG, ShopeePay)\n"
    "income: salary, bonus, interest/profit credit, tax refund\n"
    "entertainment: streaming, cinema, games\n"
    "health: pharmacy, clinic, gym\n"
    "education: university fees, PTPTN, courses, books\n"
    "other: cash withdrawal, bank fees, zakat, anything unclear"
)


def _prompt(direction: str, description: str, amount: float) -> str:
    kind = "money in" if direction == "CR" else "money out"
    return f'Transaction: "{description}" ({kind}, RM{amount:.2f})'


def _parse(text: str) -> str:
    try:
        cat = str(json.loads(text).get("category", "")).strip().lower()
    except (json.JSONDecodeError, AttributeError):
        cat = text.strip().strip('"').lower()
    return cat if cat in CATEGORIES else "other"


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    estimated: bool = False
    per_call_s: list[float] = field(default_factory=list)


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str | None = None, url: str | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")) + "/api/chat"
        self.client = httpx.Client(timeout=300)

    def classify(self, prompt: str, usage: Usage) -> str:
        r = self.client.post(
            self.url,
            json={
                "model": self.model,
                "stream": False,
                "format": ANSWER_SCHEMA,  # constrained decoding: must be a valid category
                "keep_alive": "30m",
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        r.raise_for_status()
        d = r.json()
        usage.input_tokens += d.get("prompt_eval_count", 0)
        usage.output_tokens += d.get("eval_count", 0)
        return d["message"]["content"]


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str = HAIKU_MODEL) -> None:
        import anthropic  # optional extra

        self.client = anthropic.Anthropic()
        self.model = model

    def classify(self, prompt: str, usage: Usage) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            output_config={"effort": "low"},  # simple classification, keep it cheap
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        usage.input_tokens += msg.usage.input_tokens
        usage.output_tokens += msg.usage.output_tokens
        return next((b.text for b in msg.content if b.type == "text"), "")


def estimate_claude_cost_per_1k(df: pd.DataFrame) -> float:
    """Rough USD per 1,000 rows for Claude Haiku 5.5, assuming ~4 chars per token."""
    prompts = [_prompt(*r) for r in zip(df.direction, df.description, df.amount, strict=True)]
    in_tok = np.mean([(len(SYSTEM) + len(p)) / 4 for p in prompts])
    out_tok = 12  # {"category": "groceries"}
    pin, pout = HAIKU_PRICE_PER_MTOK
    return 1000 * (in_tok * pin + out_tok * pout) / 1e6


class LLMCategoriser:
    name = "llm_zero_shot"

    def __init__(self, backend=None) -> None:
        self.backend = backend or OllamaBackend()
        self.usage = Usage()

    def fit(self, df=None, y=None) -> "LLMCategoriser":
        return self  # zero-shot

    def predict(self, df: pd.DataFrame) -> list[str]:
        out = []
        for row in zip(df.direction, df.description, df.amount, strict=True):
            t = time.perf_counter()
            out.append(_parse(self.backend.classify(_prompt(*row), self.usage)))
            dt = time.perf_counter() - t
            self.usage.calls += 1
            self.usage.seconds += dt
            self.usage.per_call_s.append(dt)
        return out

    def predict_with_conf(self, df: pd.DataFrame):
        return self.predict(df), np.ones(len(df))
