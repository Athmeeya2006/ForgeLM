# Evaluation results

Test set: `data/pii_test.jsonl` (2,000 examples, held-out template families only). Engine: SLM up.

## Headline (overlap match, overall)

| system | precision | recall | F1 | neg pass-through | fallback rate |
|--------|-----------|--------|----|------------------|---------------|
| ForgeLM firewall | 1.000 | 1.000 | 1.000 | 1.000 | 0.604 |
| regex-fallback-only | 0.999 | 1.000 | 0.999 | 0.993 | 1.000 |
| Presidio (default recognizers) | 0.645 | 0.850 | 0.733 | 0.516 | n/a |

### ForgeLM firewall, overlap match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 1.000 | 1.000 | 1.000 | 1450 |
| PHONE | 1.000 | 1.000 | 1.000 | 725 |
| EMAIL | 1.000 | 1.000 | 1.000 | 441 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 431 |
| ACCOUNT | 1.000 | 1.000 | 1.000 | 284 |
| CARD | 1.000 | 1.000 | 1.000 | 143 |
| SSN | 1.000 | 1.000 | 1.000 | 158 |
| DOB | 1.000 | 1.000 | 1.000 | 147 |
| ID | 1.000 | 1.000 | 1.000 | 394 |
| **overall** | **1.000** | **1.000** | **1.000** | 4173 |

### ForgeLM firewall, exact match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 0.901 | 0.901 | 0.901 | 1450 |
| PHONE | 0.870 | 0.870 | 0.870 | 725 |
| EMAIL | 1.000 | 1.000 | 1.000 | 441 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 431 |
| ACCOUNT | 1.000 | 1.000 | 1.000 | 284 |
| CARD | 1.000 | 1.000 | 1.000 | 143 |
| SSN | 1.000 | 1.000 | 1.000 | 158 |
| DOB | 1.000 | 1.000 | 1.000 | 147 |
| ID | 1.000 | 1.000 | 1.000 | 394 |
| **overall** | **0.943** | **0.943** | **0.943** | 4173 |

### regex-fallback-only, overlap match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 0.997 | 1.000 | 0.998 | 1450 |
| PHONE | 1.000 | 1.000 | 1.000 | 725 |
| EMAIL | 1.000 | 1.000 | 1.000 | 441 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 431 |
| ACCOUNT | 1.000 | 1.000 | 1.000 | 284 |
| CARD | 1.000 | 1.000 | 1.000 | 143 |
| SSN | 1.000 | 1.000 | 1.000 | 158 |
| DOB | 1.000 | 1.000 | 1.000 | 147 |
| ID | 1.000 | 1.000 | 1.000 | 394 |
| **overall** | **0.999** | **1.000** | **0.999** | 4173 |

Presidio per-type and exact-match tables: [presidio.md](presidio.md). Indian-format breakdown (Aadhaar, Indian phones, PIN-code addresses): [indian.md](indian.md). Latency: [latency.md](latency.md).

## Reproduce

```bash
cmake --build build -j
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port 8080 &
python eval/run_presidio.py --test data/pii_test.jsonl   # first: feeds the table
python eval/run_eval.py --test data/pii_test.jsonl
python eval/run_indian.py
python eval/run_latency.py
```
