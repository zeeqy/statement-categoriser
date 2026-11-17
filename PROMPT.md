# 07 Bank Statement Parser & Transaction Categoriser

Turn Malaysian bank statement PDFs into clean, categorised transactions. Built as a reusable library so my FYP (FinSight AI) can call it.
Tracks shown: ML/NLP, AI, data, SWE, fintech.

## Privacy rule
Real statements never enter git. `data/private/` is gitignored. Build a synthetic statement generator (realistic Malaysian descriptions: GRAB, SHOPEE, TNG EWALLET, 99 SPEEDMART, PETRONAS, DuitNow transfers, salary credits) for tests, demo and training. I will hand-label a few hundred of my own rows locally for the real evaluation.

## Part A: Parser
- Parse statement PDFs into date, description, amount, direction, balance. Ask me which bank I use and start there. pdfplumber first, OCR only if needed.
- Validation: running balance must reconcile. Flag rows that fail.
- One adapter file per bank, so adding a bank is a single file.

## Part B: Categoriser
Categories: food, groceries, transport, shopping, bills, transfers, income, entertainment, health, education, other.
Compare on the same held-out test set:
1. Keyword rules baseline
2. TF-IDF + logistic regression
3. Small embedding model + classifier
4. LLM zero-shot (Claude Haiku), with cost per 1,000 transactions
Report accuracy, macro-F1, confusion matrix, latency and cost. Then build and measure a hybrid: rules first, model second, LLM only for low-confidence rows.

## Ship
- Python package + CLI: `statements parse file.pdf --out tx.csv`
- FastAPI endpoint `POST /categorise` that FinSight AI can call
- Streamlit demo on synthetic data: upload, categorised table, spending breakdown
- Tests for parser reconciliation and the categoriser
