# statement-categoriser

**Turns Malaysian bank statement PDFs into checked, categorised transactions, using rules first, a small ML model second, and a free local LLM only for the ~10% of rows it is unsure about.**

![Streamlit demo](docs/demo.jpg)

**Live demo:** [my-statement-categoriser.streamlit.app](https://my-statement-categoriser.streamlit.app) (LLM step off on the hosted demo) · All data in this repo is synthetic.

## Problem

Budgeting apps need every transaction labelled (food, bills, transfers…). Malaysian statements are PDFs with cryptic descriptions like `POS MCD SHAH ALAM` (that's McDonald's) or `DUITNOW QR ALI BIN AHMAD`. I needed a parser and categoriser my FYP, **FinSight AI**, can call, and I wanted to know which approach actually works rather than just picking an LLM.

## Data

- **Synthetic generator** (`src/statements/synth`): 12-month histories for fake people, ~55 real Malaysian merchants (GrabFood, 99 Speedmart, Petronas, TNB, PTPTN, DuitNow…), salary on the 25th, monthly bills, a running balance. Ambiguous pairs on purpose (GrabFood vs Grab ride, Shopee vs ShopeePay).
- **Synthetic PDFs** in a Maybank-style layout (stamped *SYNTHETIC TEST STATEMENT*), used to test the parser end to end.
- **Real statements never enter git.** `data/private/` is gitignored, for hand-labelled rows that I evaluate locally.

## Key findings

Same held-out test sets for every model ([full report](reports/results.md), [notebook](notebooks/01_categoriser_comparison.ipynb)):

| Model | Seen merchants: acc / macro-F1 | **New merchants**: acc / macro-F1 | ms per 1k rows |
|---|---|---|---|
| Keyword rules | 0.951 / 0.926 | 0.891 / 0.875 | 6 |
| TF-IDF + logistic regression | 1.000 / 1.000 | 0.211 / 0.221 | 68 |
| model2vec embeddings + LR | 0.991 / 0.989 | 0.304 / 0.278 | 15 |
| LLM zero-shot (Qwen2.5 3B, local) | 0.779 / 0.748 | 0.621 / 0.621 | 138,000 |
| **Hybrid: rules → model → LLM** | 0.987 / 0.976 | **0.942 / 0.926** | 14,000 |

1. **ML models memorise shops.** TF-IDF is perfect on shops it has seen and drops to 22% on new ones. The usual random split hides this, so I added an *unseen-merchant* split that holds out whole shops.
2. **The hybrid wins where it matters.** On new merchants it beats rules by 5 points while sending only 10% of rows to the LLM, about 10× faster than the LLM alone.
3. **Model size matters.** Qwen2.5 1.5B scored 10–35%; 3B with its answer constrained to the 11 category names scored 62–78%.
4. **Cost:** the local LLM is free. Claude Haiku 5.5 instead would cost about **$0.027 per 1,000 rows** (estimated from prompt length, not measured).

The parser checks every row against the running balance: a wrong amount is flagged on that row alone, and the closing balance is checked too.

![Hybrid confusion matrix, new merchants](reports/confusion_unseen_merchant.png)

## Stack

Python 3.12 · uv · pdfplumber · pandas · scikit-learn · model2vec · Ollama (Qwen2.5 3B) · optional Anthropic SDK · FastAPI · Streamlit + Plotly · Typer · pytest · ruff · GitHub Actions

## Architecture

```mermaid
flowchart LR
    PDF[Statement PDF] --> P[pdfplumber text]
    P --> A{Bank adapter<br/>one file per bank}
    A --> R[Reconcile running balance<br/>flag bad rows]
    R --> RU{Keyword rule match?}
    RU -- yes --> OUT[Category + source]
    RU -- no --> M[TF-IDF + LR]
    M -- confidence ≥ 0.95 --> OUT
    M -- unsure --> L[LLM zero-shot<br/>Ollama local / Claude optional]
    L --> OUT
    OUT --> CLI[CLI: statements parse]
    OUT --> API[FastAPI POST /categorise]
    OUT --> UI[Streamlit demo]
```

## How to run

```powershell
uv sync --all-groups
uv run pytest -q
```

```powershell
uv run statements parse data/synthetic/statement_maybank.pdf --out tx.csv   # parse + balance check
uv run streamlit run app/streamlit_app.py                                    # demo at http://localhost:8501
uv run uvicorn statements.api:app                                            # API docs at http://localhost:8000/docs
uv run statements evaluate --no-llm                                          # re-run the comparison (add the LLM with Ollama running)
```

Call the API:

```powershell
curl -X POST http://localhost:8000/categorise -H "Content-Type: application/json" -d '{\"transactions\":[{\"description\":\"GRAB* FOOD KL\",\"amount\":23.5,\"direction\":\"DR\"}]}'
```

**Deploy (Streamlit Community Cloud):** repo `zeeqy/statement-categoriser`, branch `main`, main file `app/streamlit_app.py`, Python 3.12, no secrets. Cloud installs `app/requirements.txt` (next to the entrypoint, so it wins over the root `uv.lock`), which holds only the demo's packages.

The LLM step is **off by default**. To turn it on for free: install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, then set `$env:LLM_BACKEND="ollama"`. Claude is supported (`uv sync --extra claude`, `LLM_BACKEND=anthropic`, `ANTHROPIC_API_KEY`) but costs money. See `.env.example`.

## Limitations

- **Synthetic data is too regular.** TF-IDF hitting 100% says more about the generator than the model. The real test is hand-labelled rows from real statements, which stay local.
- **The rules have a head start.** I wrote both the rules and the generator, so even though the rules skip some names on purpose, rules accuracy is probably optimistic.
- **The Maybank layout is built from general knowledge** and has not been checked against many real statements yet. Only Maybank is supported; scanned PDFs are detected but OCR isn't implemented.
- **The local LLM is slow on CPU** (~0.14 s per row warm, ~2 min cold start), which is why it only sees the unsure rows. The hosted demo has no Ollama, so it runs rules + TF-IDF only and says so on the page: 0.887 macro-F1 on new merchants instead of 0.926 (`uv run statements evaluate --no-llm`).
- The Claude cost is an estimate; no paid calls were made.
