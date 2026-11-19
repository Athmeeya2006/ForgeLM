"""Build token / BIO-label arrays for the PII encoder.

Sources (provenance and hashes in results/SPLITS.md):
  syn   data/pii_train.jsonl, data/pii_val.jsonl     (train/gen_pii.py)
  nem   data/external/nemotron_pii/train-*.parquet   (CC BY 4.0); 2 percent of
        documents, chosen by sha1(uid), are held out as nem_val
The frozen test sets (data/pii_test.jsonl, the ai4privacy and Gretel test
rows) are never read here.

Long documents are cut into windows of at most --block tokens (stride
block - 64, so every token appears with context; overlapping tokens are
labelled in both windows).

Output data/tag/<split>.npz: ids uint16 (flat), labels int8 (flat), lens int32
(tokens per sequence). data/tag/report.json: counts, and spans per third-party
label that mapped to O (dropped).

    python train/prepare_tagging.py --tokenizer weights/tokenizer.bin --workers 6
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tagging import TYPES, bio_labels  # noqa: E402
from tokenizer import BPETokenizer      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOK = None
_BLOCK = 512


def _init(tok_path, block):
    global _TOK, _BLOCK
    _TOK = BPETokenizer.load(tok_path)
    _BLOCK = block


def _encode(item):
    """item: (text, spans[{start,end,type}]) -> list of (ids, labels) windows."""
    text, spans = item
    ids, st, en = _TOK.encode_with_offsets(text)
    lab = bio_labels(text, spans, st, en)
    if len(ids) <= _BLOCK:
        return [(ids, lab)]
    out, stride, s = [], _BLOCK - 64, 0
    while True:
        out.append((ids[s:s + _BLOCK], lab[s:s + _BLOCK]))
        if s + _BLOCK >= len(ids):
            return out
        s += stride


def syn_items(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            yield r["input"], [{"start": sp["start"], "end": sp["start"] + len(sp["text"]),
                                "type": sp["type"]} for sp in r["spans"]]


def nem_items(path, label_map, want_val, dropped):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["uid", "text", "spans"]).to_pydict()
    for uid, text, spans in zip(t["uid"], t["text"], t["spans"]):
        is_val = int(hashlib.sha1(uid.encode()).hexdigest(), 16) % 50 == 0
        if is_val != want_val:
            continue
        out = []
        for sp in ast.literal_eval(spans):
            typ = label_map.get(sp["label"])
            if typ is None:
                dropped[sp["label"]] += 1
                continue
            if text[sp["start"]:sp["end"]] != sp["text"]:
                dropped["<offset mismatch>"] += 1
                continue
            out.append({"start": sp["start"], "end": sp["end"], "type": typ})
        yield text, out


def build(name, items, pool, out_dir):
    ids, labels, lens = [], [], []
    n_docs = 0
    for wins in pool.imap(_encode, items, chunksize=256):
        n_docs += 1
        for a, b in wins:
            ids.extend(a); labels.extend(b); lens.append(len(a))
    ids_a = np.asarray(ids, dtype=np.uint16)
    lab_a = np.asarray(labels, dtype=np.int8)
    np.savez(os.path.join(out_dir, f"{name}.npz"), ids=ids_a, labels=lab_a,
             lens=np.asarray(lens, dtype=np.int32))
    counts = np.bincount(lab_a, minlength=1 + 2 * len(TYPES))
    ent = {t: int(counts[1 + 2 * k]) for k, t in enumerate(TYPES)}
    print(f"{name}: {n_docs:,} docs -> {len(lens):,} seqs, {len(ids_a):,} tokens, "
          f"{100 * (1 - counts[0] / max(1, len(lab_a))):.1f}% entity tokens")
    return {"docs": n_docs, "seqs": len(lens), "tokens": int(len(ids_a)),
            "entities_by_type(B tags)": ent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="weights/tokenizer.bin")
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="data/tag")
    ap.add_argument("--skip-nemotron", action="store_true")
    ap.add_argument("--nemotron", default="data/external/nemotron_pii/train-00000-of-00001.parquet")
    ap.add_argument("--syn-train", default="data/pii_train.jsonl")
    ap.add_argument("--syn-val", default="data/pii_val.jsonl")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lm = yaml.safe_load(open(os.path.join(ROOT, "train", "label_map.yaml")))
    report = {"tokenizer": args.tokenizer, "block": args.block, "splits": {}}
    with Pool(args.workers, initializer=_init, initargs=(args.tokenizer, args.block)) as pool:
        report["splits"]["syn_train"] = build("syn_train", syn_items(args.syn_train), pool, args.out)
        report["splits"]["syn_val"] = build("syn_val", syn_items(args.syn_val), pool, args.out)
        if not args.skip_nemotron:
            pq_path = args.nemotron
            for name, want_val in (("nem_train", False), ("nem_val", True)):
                dropped = collections.Counter()
                report["splits"][name] = build(
                    name, nem_items(pq_path, lm["nemotron_pii"], want_val, dropped), pool, args.out)
                report["splits"][name]["dropped_spans_by_label"] = dict(dropped.most_common())
                print(f"  {name}: {sum(dropped.values()):,} spans mapped to O "
                      f"({len(dropped)} labels)")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
