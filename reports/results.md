# Categoriser comparison (synthetic data)

## random split  (train 3735, test 933)

| model | accuracy | macro-F1 | ms / 1k rows | USD / 1k rows |
|---|---|---|---|---|
| rules | 0.951 | 0.926 | 5.9 | 0 |
| tfidf_lr | 1.000 | 1.000 | 67.8 | 0 |
| embed_lr | 0.991 | 0.989 | 14.5 | 0 |
| llm_zero_shot | 0.779 | 0.748 | 137835.2 | 0 |
| hybrid | 0.987 | 0.976 | 67.8 | 0 |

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
| rules | 0.891 | 0.875 | 7.6 | 0 |
| tfidf_lr | 0.211 | 0.221 | 79.8 | 0 |
| embed_lr | 0.304 | 0.278 | 18.6 | 0 |
| llm_zero_shot | 0.621 | 0.621 | 138680.7 | 0 |
| hybrid | 0.942 | 0.926 | 14114.3 | 0 |

Hybrid uses `tfidf_lr` with threshold 0.95; routing {'rules': 0.8988, 'model': 0.0, 'llm': 0.1012}.
Claude Haiku 5.5 would cost about **$0.027 per 1,000 rows** (estimate from prompt length, not measured).

| threshold | share sent to LLM | accuracy | macro-F1 |
|---|---|---|---|
| 0.3 | 4.5% | 0.891 | 0.879 |
| 0.4 | 8.2% | 0.923 | 0.909 |
| 0.5 | 10.1% | 0.942 | 0.926 |
| 0.6 | 10.1% | 0.942 | 0.926 |
| 0.7 | 10.1% | 0.942 | 0.926 |
| 0.8 | 10.1% | 0.942 | 0.926 |
| 0.9 | 10.1% | 0.942 | 0.926 |
| 0.95 | 10.1% | 0.942 | 0.926 |
