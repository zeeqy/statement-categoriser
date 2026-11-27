# LEARN: statement-categoriser (project 07)

## 1. What it does

It reads a Malaysian bank statement PDF (Maybank layout), pulls out each transaction, and checks every row against the running balance so parsing mistakes get caught. It then labels each transaction with one of 11 spending categories, using keyword rules first, a TF-IDF model second, and a free local LLM only for rows the model is unsure about. I compared four approaches on the same held-out data and shipped the best mix as a CLI, a FastAPI endpoint and a Streamlit demo.

## 2. Decisions

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Training data | Synthetic generator | My real statements | Real statements can't go in a public repo. Synthetic data also gives perfect labels. Real rows stay in gitignored `data/private/` for local checks. |
| PDF reading | pdfplumber text + regex per bank | OCR, or camelot tables | Bank PDFs have a text layer, so OCR is slower and adds errors. Regex on text lines copes with wrapped descriptions better than table detection. |
| Bank support | One adapter file per bank (`adapters/maybank.py`) | One big parser with if/else | Adding a bank means adding one file with `detect()` and `parse()`; nothing else changes. |
| Reconciliation | Compare each row with the *previous printed* balance | Recompute from the opening balance | Recomputing makes one bad row break every row after it. Comparing with the printed balance flags only the bad row. |
| Evaluation split | Random **and** unseen-merchant splits | Random split only | The random split puts the same shops in train and test, so TF-IDF looked perfect (1.000). Holding out whole shops shows the real problem (0.221). |
| LLM | Qwen2.5 3B via Ollama, local | Claude Haiku (paid) | I wanted the project free. Claude is built in as an option with a cost estimate (~$0.027 per 1k rows). |
| LLM output | JSON schema with an enum of the 11 categories (constrained decoding) | Free text and parse it | Small models wander off the list; the schema forces a valid answer. |
| Model size | 3B | 1.5B | 1.5B collapsed to "transfers" (10–35% accuracy). 3B reached 62–78%. |
| Hybrid order | Rules → model → LLM | LLM for everything | Rules and the model are about 2000× faster. The LLM only sees ~10% of rows, so it's about 10× faster than LLM-only and more accurate. |
| Hybrid cut-off | Tuned on a validation split of the same kind as the test split | Tuned on a random validation split | Random validation picked 0.3 and almost never called the LLM (0.891). Matching the split picked 0.95 (0.942). The test set was never used for tuning. |
| Model in production | TF-IDF + LR, trained at startup | Saved model file | Training takes ~9 s, so there are no binary files in git and no version mismatches. |

## 3. Concepts

- **Running-balance reconciliation**: previous balance ± amount should equal this row's printed balance (within 0.005). It's a free correctness check for the parser. `src/statements/reconcile.py`
- **TF-IDF**: turns text into word and character n-gram counts, weighted down when a term is common everywhere. Character n-grams (2–5) help with truncated names like `SPEEDMAR`. `src/statements/categorise/models.py`
- **Logistic regression confidence**: `predict_proba` gives a probability per class; the highest is used as confidence and is the signal for routing to the LLM. `models.py`, `hybrid.py`
- **Static embeddings (model2vec)**: a small model that maps each token to a fixed vector and averages them. No transformer at run time, so it's fast and CPU-only, but it knows less than a full model. `models.py`
- **Macro-F1**: the F1 score averaged across categories with equal weight, so rare categories like education count as much as food. Accuracy alone would hide a bad small class. `evaluate.py`
- **Data leakage via merchants**: if the same shop is in train and test, the model memorises the name, not the idea. The unseen-merchant split stops this. `src/statements/categorise/data.py`
- **Constrained decoding**: the LLM server only lets the model produce tokens that fit a JSON schema, so the answer is always a valid category. `src/statements/categorise/llm.py`
- **Threshold tuning on validation**: pick the smallest cut-off where the model is ≥98% right on the rows it keeps. Picking on the test set would inflate the score. `evaluate.py: pick_threshold`
- **FastAPI lifespan**: code that runs once at startup (train the model) and once at shutdown. `src/statements/api.py`

## 4. Interview questions

1. **Why not just use an LLM for everything?** On my data it was the least accurate (0.62 on new shops) and slowest (138 s per 1k rows on CPU). Rules and a small model handle about 90% of rows almost instantly, so the LLM only needs to handle what they can't.
2. **TF-IDF scored 100%. Isn't that great?** No. It means the test shops were also in training and the synthetic descriptions are very regular. On shops it hadn't seen it scored 22%. That's why I report both splits.
3. **How do you know the parser is right?** Every row is checked against the running balance printed on the statement, plus the closing balance. A test changes one amount and checks that only that row is flagged.
4. **How would you add CIMB?** Write `adapters/cimb.py` with `detect()` (text that only appears on CIMB statements) and `parse()`, register it, and add a synthetic CIMB PDF test.
5. **How did you pick the confidence cut-off?** I swept 0.3–0.95 on a validation split carved from the training data, of the same kind as the test split, and took the smallest cut-off where the model was at least 98% right on the rows it kept.
6. **How would you handle a scanned PDF?** It's detected now (no text layer) with a clear error. Next step would be OCR, e.g. Tesseract, with the balance check catching OCR digit errors.
7. **What does it cost?** Free as built: a local model. With Claude Haiku 5.5 it would be about $0.027 per 1,000 rows, estimated from prompt length. Since only ~10% of rows reach the LLM, that's about $0.003 per 1k rows in the hybrid.
8. **How is privacy handled?** Real statements are gitignored and never used in the repo. The demo uses synthetic data, and an uploaded PDF is parsed from a temp file that's deleted straight away. The local LLM means no transaction text leaves the machine.
9. **Why macro-F1 and not accuracy?** Categories are imbalanced (lots of food, few education). Macro-F1 gives each category equal weight, so a model that ignores small categories can't hide.
10. **What would you do with real user data?** Hand-label a few hundred real rows, measure on those, then use user corrections as new training data, and retrain the model periodically while rules cover brand-new shops.

## 5. Weaknesses and how to say them

- **Synthetic data.** "All numbers are on synthetic data, which is too regular; the TF-IDF 100% proves it. I'd trust the gaps between methods more than the absolute numbers."
- **Rules have a head start.** "I wrote the rules and the generator, so the rules probably look better than they would on real statements, even though I left some names out on purpose."
- **One bank, untested on many real PDFs.** "The Maybank layout is based on what I know of their statements, and I still need to confirm it on my own real statements locally. The balance check would catch most layout mistakes."
- **Small local LLM.** "A 3B model on CPU is slow and only 62% accurate alone. A hosted model would be better, and I estimated its cost rather than paying for it. The public demo has no LLM at all, so it shows rules + TF-IDF: 0.887 macro-F1 on new shops instead of 0.926, and the page says so."
- **No OCR yet.** "Scanned statements are detected but not supported."

## 6. Resume bullets

- **[ML]** Benchmarked keyword rules, TF-IDF, embeddings and a local LLM for transaction categorisation on a held-out unseen-merchant split; showed TF-IDF drops from 100% to 22% macro-F1 on new merchants, exposing leakage hidden by random splits.
- **[AI]** Built a rules → ML → LLM hybrid that sends only 10% of rows to a free local Qwen2.5 3B, raising macro-F1 on new merchants from 0.875 to 0.926 and running about 10× faster than LLM-only.
- **[SWE]** Shipped a Python package with a CLI, a FastAPI `/categorise` endpoint and a Streamlit demo; the PDF parser checks every row against the running balance, with 29 tests in GitHub Actions CI.
