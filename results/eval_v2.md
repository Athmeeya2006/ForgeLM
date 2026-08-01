# V2 evaluation results

## Tier 1 secrets benchmark (seeded corpus)

200 planted machine secrets across 7 types in realistic text with decoys.

- overall recall: **1.000** (gate: 1.000)
- overall precision: **1.000** (gate: >= 0.95)
- gitleaks comparison: NOT RUN (gitleaks binary not installed)

| type | planted | recall |
|------|---------|--------|
| API_KEY | 18 | 1.000 |
| CONN_STRING | 33 | 1.000 |
| JWT | 22 | 1.000 |
| PASSWORD | 36 | 1.000 |
| PRIVATE_KEY | 27 | 1.000 |
| SECRET | 37 | 1.000 |
| WEBHOOK | 27 | 1.000 |

## End-to-end structured PII through /redact_file

Fixtures generated in memory (txt/docx/xlsx) with known ground truth.

| format | gold spans | recall |
|--------|-----------|--------|
| docx | 4 | 1.000 |
| txt | 6 | 1.000 |
| xlsx | 1 | 1.000 |

## Reproduce

```bash
python tools/make_secrets_corpus.py
python eval/run_eval_v2.py
```
