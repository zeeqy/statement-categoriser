# Demo video script: statement-categoriser (about 80 seconds)

All numbers are from `reports/results.md` (synthetic data) and the Streamlit demo with its default settings (3 months, seed 101).

**Hook (0:00–0:07)**
On screen: a raw line from a statement, `POS MCD SHAH ALAM`, then the same row labelled "food".
Say: "Bank statements say things like 'POS MCD SHAH ALAM'. I built a tool that turns a Malaysian statement PDF into labelled spending, and I tested which AI approach actually works."

**Shot 1: the PDF goes in (0:07–0:20)**
On screen: Streamlit demo, "Synthetic sample", click "Download the sample PDF" and open it briefly (the SYNTHETIC stamp is visible), back to the app.
Say: "This is a fake Maybank-style statement from my generator. Real statements never go in the repo. The parser reads 160 transactions from three months."

**Shot 2: the balance check (0:20–0:32)**
On screen: the metric row: 160 transactions, 0 rows failing the balance check, closing balance matches "yes".
Say: "Every row is checked against the running balance printed on the statement. If the parser misreads one amount, only that row is flagged, so I know the numbers are right before anything gets categorised."

**Shot 3: categories and charts (0:32–0:45)**
On screen: scroll to "Spending by category" and "Spending per month", then the table with its `category` and `source` columns.
Say: "Each row gets one of 11 categories. The source column shows who decided: a keyword rule, the machine-learning model, or the LLM."

**Shot 4: the finding (0:45–1:02)**
On screen: "Model comparison" tab, the unseen-merchant table, highlighting TF-IDF 0.221 and the hybrid 0.926.
Say: "The interesting part. TF-IDF scored a perfect 1.000 on a normal random split, but only 0.221 macro-F1 on shops it had never seen. It was memorising shop names. On new shops the hybrid scores 0.926, against 0.875 for rules alone."

**Shot 5: why hybrid (1:02–1:14)**
On screen: README key-findings table, ms-per-1k column: LLM alone 138,000 ms, hybrid 14,000 ms.
Say: "The local LLM alone was the weakest at 0.621 and the slowest. In the hybrid it only sees the 10% of rows the model is unsure about, so it is about ten times faster and more accurate. It runs free on my laptop; Claude would cost about 2.7 cents per thousand rows."

**Closing (1:14–1:20)**
On screen: the blue "LLM step is off here" note, then the repo page.
Say: "The hosted demo runs without the LLM and says so: 0.887 instead of 0.926. Code, tests and the full comparison are on GitHub."
