# Categoriser comparison (synthetic data)

## random split  (train 3735, test 933)

| model | accuracy | macro-F1 | ms / 1k rows | USD / 1k rows |
|---|---|---|---|---|
| rules | 0.951 | 0.926 | 10.8 | 0 |
| tfidf_lr | 1.000 | 1.000 | 90.5 | 0 |
| embed_lr | 0.993 | 0.991 | 22.8 | 0 |
| llm_zero_shot | 0.353 | 0.336 | 122812.7 | 0 |
| hybrid | 0.987 | 0.976 | 90.5 | 0 |

Hybrid uses `tfidf_lr` with threshold 0.3; routing {'rules': 0.9582, 'model': 0.0418, 'llm': 0.0}.
Claude Haiku 5.5 would cost about **$0.027 per 1,000 rows** (estimate from prompt length, not measured).

| threshold | share sent to LLM | accuracy | macro-F1 |
|---|---|---|---|
| 0.3 | 0.0% | 0.987 | 0.976 |
| 0.4 | 0.0% | 0.987 | 0.976 |
| 0.5 | 0.0% | 0.987 | 0.976 |
| 0.6 | 0.0% | 0.987 | 0.976 |
| 0.7 | 0.1% | 0.986 | 0.974 |
| 0.8 | 0.1% | 0.986 | 0.974 |
| 0.9 | 0.1% | 0.986 | 0.974 |
| 0.95 | 0.1% | 0.986 | 0.974 |

## unseen_merchant split  (train 3591, test 1077)

| model | accuracy | macro-F1 | ms / 1k rows | USD / 1k rows |
|---|---|---|---|---|
| rules | 0.891 | 0.875 | 7.9 | 0 |
| tfidf_lr | 0.214 | 0.218 | 96.3 | 0 |
| embed_lr | 0.300 | 0.284 | 24.7 | 0 |
| llm_zero_shot | 0.098 | 0.114 | 120524.4 | 0 |
| hybrid | 0.891 | 0.879 | 5471.7 | 0 |

Hybrid uses `tfidf_lr` with threshold 0.3; routing {'rules': 0.8988, 'model': 0.0566, 'llm': 0.0446}.
Claude Haiku 5.5 would cost about **$0.027 per 1,000 rows** (estimate from prompt length, not measured).

| threshold | share sent to LLM | accuracy | macro-F1 |
|---|---|---|---|
| 0.3 | 4.5% | 0.891 | 0.879 |
| 0.4 | 7.1% | 0.891 | 0.875 |
| 0.5 | 10.1% | 0.891 | 0.873 |
| 0.6 | 10.1% | 0.891 | 0.873 |
| 0.7 | 10.1% | 0.891 | 0.873 |
| 0.8 | 10.1% | 0.891 | 0.873 |
| 0.9 | 10.1% | 0.891 | 0.873 |
| 0.95 | 10.1% | 0.891 | 0.873 |
