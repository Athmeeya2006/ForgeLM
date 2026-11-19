"""Phase 2 headline evaluation: every system through the real firewall code
path (proxy.redactor.redact_text), on every test set, on one CPU.

    python eval/run_tagging_eval.py --systems systems.json --out results/tagging_eval.json

systems.json: [{"name": ..., "kind": "regex" | "engine" | "hf" | "presidio",
                "url": engine URL (kind engine), "mode": "tag" | "generate",
                "path": HF model dir (kind hf)}]

Test sets (all frozen; provenance in results/SPLITS.md):
  synthetic  data/pii_test.jsonl (2,000 rows, held-out template families)
  ai4privacy 1,000 English validation rows of ai4privacy/pii-masking-400k
  gretel     gretelai/gretel-pii-masking-en-v1 test split (first --gretel-n rows)

Metrics per system and set:
  typed overlap / exact P, R, F1 per type and micro-overall (a prediction
    counts only for its own type; firewall types outside the 9 are ignored);
  masked recall: share of gold spans (any of the 9 types) overlapped by ANY
    prediction of any type, i.e. the value did not leave the machine;
  masked precision: predictions overlapping any gold PII span (including
    labels outside the 9 types, e.g. usernames);
  latency per row: mean and p95 (wall clock of redact_text);
  PR points per type for model systems (score threshold sweep, decode at 0.15).
Also writes 30 sampled misses and 30 sampled false positives (seeded) per
model system on the external sets, for the error analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tag_common import (ROOT, TYPES, HFEngine, load_ai4privacy, load_gretel,  # noqa: E402
                        load_synthetic)

from proxy import redactor              # noqa: E402
from proxy.settings import settings     # noqa: E402


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def score(rows, preds):
    """preds: per row list of (s, e, type). Returns the metric dict."""
    out = {"typed_overlap": {}, "typed_exact": {}, "masked_recall": {}}
    for match in ("typed_overlap", "typed_exact"):
        tot = [0, 0, 0, 0]
        for t in TYPES + ("ALL",):
            if t == "ALL":
                tp_p, n_p, tp_r, n_g = tot
            else:
                tp_p = n_p = tp_r = n_g = 0
                for row, pr in zip(rows, preds):
                    g = [(s, e) for s, e, ty in row["gold"] if ty == t]
                    p = [(s, e) for s, e, ty in pr if ty == t]
                    if match == "typed_exact":
                        hit = lambda a, b: a == b          # noqa: E731
                    else:
                        hit = ov
                    n_g += len(g)
                    n_p += len(p)
                    tp_r += sum(1 for a in g if any(hit(a, b) for b in p))
                    tp_p += sum(1 for b in p if any(hit(a, b) for a in g))
                for i, v in enumerate((tp_p, n_p, tp_r, n_g)):
                    tot[i] += v
            p = tp_p / n_p if n_p else None
            r = tp_r / n_g if n_g else None
            f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
            out[match][t] = {"p": p, "r": r, "f1": f, "n_gold": n_g, "n_pred": n_p}
    for t in TYPES + ("ALL",):
        hit = n = 0
        for row, pr in zip(rows, preds):
            for s, e, ty in row["gold"]:
                if t != "ALL" and ty != t:
                    continue
                n += 1
                hit += any(ov((s, e), (a, b)) for a, b, _ in pr)
        out["masked_recall"][t] = {"r": hit / n if n else None, "n_gold": n}
    good = tot_p = 0
    for row, pr in zip(rows, preds):
        allg = [(s, e) for s, e, _ in row["gold"]] + row["other"]
        for a, b, _ in pr:
            tot_p += 1
            good += any(ov((a, b), g) for g in allg)
    out["masked_precision"] = good / tot_p if tot_p else None
    return out


def make_system(spec):
    kind = spec["kind"]
    if kind == "presidio":
        from presidio_analyzer import AnalyzerEngine
        an = AnalyzerEngine()
        pmap = {"PERSON": "NAME", "PHONE_NUMBER": "PHONE", "EMAIL_ADDRESS": "EMAIL",
                "LOCATION": "ADDRESS", "CREDIT_CARD": "CARD", "US_SSN": "SSN",
                "US_BANK_NUMBER": "ACCOUNT", "IBAN_CODE": "ACCOUNT", "DATE_TIME": "DATE",
                "US_DRIVER_LICENSE": "ID", "US_PASSPORT": "ID", "IN_PAN": "ID",
                "IN_AADHAAR": "ID", "UK_NHS": "ID", "US_ITIN": "ID"}
        return lambda text: [(x.start, x.end, pmap.get(x.entity_type, "OTHER"))
                             for x in an.analyze(text=text, language="en")], None
    if kind == "regex":
        eng = None
    elif kind == "hf":
        eng = HFEngine(spec["path"], threads=spec.get("threads"))
    else:
        from proxy.engine_client import EngineClient
        eng = EngineClient(base_url=spec["url"], timeout_s=120)

    default_th = settings.tag_thresholds

    def run(text):
        settings.tier3_mode = spec.get("mode", "tag")
        settings.tag_thresholds = spec.get("thresholds", default_th)
        redactor.CACHE.clear()
        res = redactor.redact_text(text, eng)
        return [(e["start"], e["end"], e["type"] if e["type"] in TYPES else "OTHER")
                for e in res["entities"]]
    return run, eng


def pr_points(rows, eng, decode_min=0.15):
    """Per-type (threshold, P, R) for a tagger engine, typed overlap."""
    dec = [[(d["start"], d["end"], d["type"], d["score"]) for d in eng.tag(r["text"], decode_min)]
           for r in rows]
    pts = {}
    for t in TYPES:
        pts[t] = []
        for thr in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            tp_p = n_p = tp_r = n_g = 0
            for row, pr in zip(rows, dec):
                g = [(s, e) for s, e, ty in row["gold"] if ty == t]
                p = [(s, e) for s, e, ty, sc in pr if ty == t and sc >= thr]
                n_g += len(g)
                n_p += len(p)
                tp_r += sum(1 for a in g if any(ov(a, b) for b in p))
                tp_p += sum(1 for b in p if any(ov(a, b) for a in g))
            if n_g:
                pts[t].append({"thr": thr, "p": tp_p / n_p if n_p else None, "r": tp_r / n_g})
    return pts


def samples(rows, preds, k=30, seed=0):
    rng = random.Random(seed)
    miss, fp = [], []
    for row, pr in zip(rows, preds):
        txt = row["text"]
        for s, e, t in row["gold"]:
            if not any(ov((s, e), (a, b)) for a, b, _ in pr):
                miss.append({"id": row["id"], "type": t, "text": txt[s:e],
                             "context": txt[max(0, s - 40):e + 40]})
        allg = [(s, e) for s, e, _ in row["gold"]] + row["other"]
        for a, b, t in pr:
            if not any(ov((a, b), g) for g in allg):
                fp.append({"id": row["id"], "pred_type": t, "text": txt[a:b],
                           "context": txt[max(0, a - 40):b + 40]})
    return {"n_miss": len(miss), "n_fp": len(fp),
            "miss": rng.sample(miss, min(k, len(miss))), "fp": rng.sample(fp, min(k, len(fp)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tagging_eval.json"))
    ap.add_argument("--gretel-n", type=int, default=2000)
    ap.add_argument("--sets", default="synthetic,ai4privacy,gretel")
    ap.add_argument("--merge-into", default=None,
                    help="add these systems to an existing results file (other systems kept)")
    args = ap.parse_args()
    specs = json.load(open(args.systems))
    loaders = {"synthetic": load_synthetic, "ai4privacy": load_ai4privacy,
               "gretel": lambda: load_gretel(n=args.gretel_n)}
    sets = {k: loaders[k]() for k in args.sets.split(",")}
    res = {"cpu": cpu_model(), "threads": os.environ.get("OMP_NUM_THREADS"),
           "sets": {k: len(v) for k, v in sets.items()}, "systems": {}}
    if args.merge_into and os.path.exists(args.merge_into):
        res = json.load(open(args.merge_into))
    for spec in specs:
        name = spec["name"]
        try:
            run, eng = make_system(spec)
        except Exception as e:  # e.g. presidio not installed: reported, not hidden
            res["systems"][name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{name}: not run ({e})")
            continue
        sysres = {"spec": spec, "sets": {}, "cpu": cpu_model(),
                  "threads": os.environ.get("OMP_NUM_THREADS")}
        for sname, rows in sets.items():
            preds, lat = [], []
            for row in rows:
                t0 = time.perf_counter()
                preds.append(run(row["text"]))
                lat.append(1000 * (time.perf_counter() - t0))
            m = score(rows, preds)
            m["latency_ms"] = {"mean": statistics.fmean(lat),
                               "p95": sorted(lat)[int(0.95 * (len(lat) - 1))]}
            if eng is not None and spec.get("mode", "tag") == "tag" and hasattr(eng, "tag"):
                m["pr"] = pr_points(rows, eng)
            if sname != "synthetic" and spec["kind"] in ("engine", "hf"):
                m["errors"] = samples(rows, preds)
            sysres["sets"][sname] = m
            o = m["typed_overlap"]["ALL"]
            print(f"{name:28s} {sname:10s} typed P {o['p'] or 0:.3f} R {o['r'] or 0:.3f} "
                  f"F1 {o['f1'] or 0:.3f} | masked R {m['masked_recall']['ALL']['r'] or 0:.3f} "
                  f"P {m['masked_precision'] or 0:.3f} | {m['latency_ms']['mean']:.1f} ms",
                  flush=True)
        res["systems"][name] = sysres
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
