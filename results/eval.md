# Evaluation results

Test set: `data/pii_test.jsonl` (2,000 examples, held-out template families only). Engine: SLM up.

## Headline (overlap match, overall)

| system | precision | recall | F1 | neg pass-through | fallback rate |
|--------|-----------|--------|----|------------------|---------------|
| ForgeLM firewall | 0.940 | 0.940 | 0.940 | 1.000 | 0.593 |
| regex-fallback-only | 0.918 | 0.919 | 0.918 | 0.994 | 1.000 |
| Presidio | see results/presidio.md (run eval/run_presidio.py) |

### ForgeLM firewall, overlap match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 1.000 | 1.000 | 1.000 | 1463 |
| PHONE | 0.837 | 1.000 | 0.911 | 710 |
| EMAIL | 1.000 | 1.000 | 1.000 | 463 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 442 |
| ACCOUNT | 1.000 | 0.548 | 0.708 | 305 |
| CARD | 1.000 | 0.087 | 0.159 | 127 |
| SSN | 1.000 | 1.000 | 1.000 | 143 |
| DOB | 1.000 | 1.000 | 1.000 | 149 |
| ID | 0.778 | 1.000 | 0.875 | 407 |
| **overall** | **0.940** | **0.940** | **0.940** | 4209 |

### ForgeLM firewall, exact match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 0.899 | 0.899 | 0.899 | 1463 |
| PHONE | 0.708 | 0.845 | 0.770 | 710 |
| EMAIL | 1.000 | 1.000 | 1.000 | 463 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 442 |
| ACCOUNT | 1.000 | 0.548 | 0.708 | 305 |
| CARD | 1.000 | 0.087 | 0.159 | 127 |
| SSN | 1.000 | 1.000 | 1.000 | 143 |
| DOB | 1.000 | 1.000 | 1.000 | 149 |
| ID | 0.778 | 1.000 | 0.875 | 407 |
| **overall** | **0.878** | **0.878** | **0.878** | 4209 |

### regex-fallback-only, overlap match

| type | precision | recall | F1 | support |
|------|-----------|--------|----|---------|
| NAME | 0.997 | 1.000 | 0.999 | 1463 |
| PHONE | 0.758 | 1.000 | 0.862 | 710 |
| EMAIL | 1.000 | 1.000 | 1.000 | 463 |
| ADDRESS | 1.000 | 1.000 | 1.000 | 442 |
| ACCOUNT | 1.000 | 0.256 | 0.407 | 305 |
| CARD | 1.000 | 0.087 | 0.159 | 127 |
| SSN | 1.000 | 1.000 | 1.000 | 143 |
| DOB | 1.000 | 1.000 | 1.000 | 149 |
| ID | 0.778 | 1.000 | 0.875 | 407 |
| **overall** | **0.918** | **0.919** | **0.918** | 4209 |

## Reproduce

```bash
cmake --build build -j
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port 8080 &
python eval/run_eval.py --test data/pii_test.jsonl
python eval/run_presidio.py --test data/pii_test.jsonl
python eval/run_latency.py
```
