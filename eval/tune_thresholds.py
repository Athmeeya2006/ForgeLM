"""Choose the encoder's decode threshold and per-type score thresholds on the
VALIDATION splits only (never on a test set), recall first.

    python eval/tune_thresholds.py --engine-url http://127.0.0.1:18101 \
        --nemotron /path/train-00000-of-00001.parquet --out configs/tag_thresholds.json

Validation data: data/pii_val.jsonl (held-out template families, synthetic)
and the 2 percent Nemotron-PII validation documents. Objective: F2 (recall
weighted 2x over precision) on typed overlap matching, computed separately on
each validation set and averaged, so the 3k short synthetic rows and the 2k
long documents count equally.

  1. For each decode min_prob in the grid, decode every row once.
  2. Pick the min_prob whose mean (over types) of the best per-type F2 is
     highest.
  3. At that min_prob, each type's score threshold is the one with the best
     F2 for that type.
The chosen values, the grid results and the data hashes go into the JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tag_common import ROOT, TYPES, HFEngine, load_nemotron_val, load_synthetic  # noqa: E402

MIN_PROBS = [0.15, 0.25, 0.35, 0.5]
THRS = [round(0.05 * i, 2) for i in range(20)]


def fbeta(p, r, beta=2.0):
    b2 = beta * beta
    return (1 + b2) * p * r / max(1e-12, b2 * p + r)


def stats(rows, preds, t, thr):
    """typed overlap P/R for type t at score threshold thr."""
    tp_p = n_p = tp_r = n_g = 0
    for row, pr in zip(rows, preds):
        g = [(s, e) for s, e, ty in row["gold"] if ty == t]
        p = [(s, e) for s, e, ty, sc in pr if ty == t and sc >= thr]
        n_g += len(g)
        n_p += len(p)
        tp_r += sum(1 for a in g if any(a[0] < b[1] and b[0] < a[1] for b in p))
        tp_p += sum(1 for b in p if any(a[0] < b[1] and b[0] < a[1] for a in g))
    return (tp_p / n_p if n_p else 1.0), (tp_r / n_g if n_g else None)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-url", default=None)
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--nemotron", required=True)
    ap.add_argument("--model-name", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "configs", "tag_thresholds.json"))
    args = ap.parse_args()
    if args.hf_model:
        eng = HFEngine(args.hf_model)
    else:
        from proxy.engine_client import EngineClient
        eng = EngineClient(base_url=args.engine_url, timeout_s=120)
    sets = {"syn_val": load_synthetic("data/pii_val.jsonl"),
            "nem_val": load_nemotron_val(args.nemotron)}
    t0 = time.time()
    import tagging
    # one forward pass per text; decode at every min_prob locally (tagging.decode
    # is the Python mirror of the engine's decode, held equal by the parity test)
    fwd = {k: [eng.tag_probs(r["text"]) for r in rows] for k, rows in sets.items()}
    decoded = {m: {k: [[(d["start"], d["end"], d["type"], d["score"])
                        for d in tagging.decode(r["text"], p, s, e, m)]
                       for r, (p, s, e) in zip(rows, fwd[k])] for k, rows in sets.items()}
               for m in MIN_PROBS}
    print(f"decoded {sum(len(v) for v in sets.values())} rows x {len(MIN_PROBS)} min_probs "
          f"in {time.time() - t0:.0f}s")

    grid, best_m, best_val = {}, None, -1.0
    for m in MIN_PROBS:
        per_type = {}
        for t in TYPES:
            best = (-1.0, 0.0)
            for thr in THRS:
                fs = []
                for k, rows in sets.items():
                    p, r = stats(rows, decoded[m][k], t, thr)
                    if r is not None:
                        fs.append(fbeta(p, r))
                f = sum(fs) / len(fs) if fs else 0.0
                if f > best[0]:
                    best = (f, thr)
            per_type[t] = {"f2": round(best[0], 4), "thr": best[1]}
        mean = sum(v["f2"] for v in per_type.values()) / len(TYPES)
        grid[str(m)] = {"mean_f2": round(mean, 4), "per_type": per_type}
        print(f"min_prob {m}: mean best F2 {mean:.4f}")
        if mean > best_val:
            best_m, best_val = m, mean
    chosen = grid[str(best_m)]["per_type"]
    out = {
        "min_prob": best_m,
        "per_type": {t: chosen[t]["thr"] for t in TYPES},
        "objective": "F2 (recall-first), typed overlap, mean of syn_val and nem_val",
        "model": args.model_name or args.hf_model or args.engine_url,
        "validation": {"syn_val": {"path": "data/pii_val.jsonl",
                                   "sha256": sha(os.path.join(ROOT, "data/pii_val.jsonl")),
                                   "rows": len(sets["syn_val"])},
                       "nem_val": {"path": os.path.basename(args.nemotron),
                                   "sha256": sha(args.nemotron), "rows": len(sets["nem_val"]),
                                   "split": "sha1(uid) % 50 == 0"}},
        "grid": grid,
        "note": "tuned on validation data only; never on any test split",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}: min_prob {best_m}, per-type {out['per_type']}")


if __name__ == "__main__":
    main()
