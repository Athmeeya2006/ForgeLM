"""Shared pieces for the Phase 2 evaluation (eval/run_tagging_eval.py,
eval/tune_thresholds.py): dataset loaders in one format, and an in-process
"engine" for the Hugging Face baseline so it runs through the same firewall
code path as the C++ encoder.

Row format: {"id", "text", "gold": [(start, end, TYPE)], "other": [(start, end)]}
`other` holds gold PII spans whose label is not one of the 9 firewall types
(usernames, passwords, ...): a prediction overlapping them is not counted as
a false positive in the type-agnostic "masked" precision.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))

TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID")


def _label_map(section: str) -> dict:
    import yaml
    with open(os.path.join(ROOT, "train", "label_map.yaml")) as f:
        return yaml.safe_load(f)[section]


def load_synthetic(path="data/pii_test.jsonl") -> list:
    rows = []
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            gold = [(s["start"], s["start"] + len(s["text"]), s["type"]) for s in r["spans"]]
            rows.append({"id": f"syn{i}", "text": r["input"], "gold": gold, "other": []})
    return rows


def load_ai4privacy(path="data/external/ai4privacy_400k_val_en_1000.json") -> list:
    lm = _label_map("ai4privacy_400k")
    rows = []
    for r in json.load(open(os.path.join(ROOT, path))):
        gold, other = [], []
        for m in r["privacy_mask"]:
            t = lm.get(m["label"])
            (gold.append((m["start"], m["end"], t)) if t else other.append((m["start"], m["end"])))
        rows.append({"id": r["uid"], "text": r["source_text"], "gold": gold, "other": other})
    return rows


def load_gretel(path="data/external/gretel_pii_en/test-00000-of-00001.parquet", n=None) -> list:
    """Gretel lists entity strings without offsets: every occurrence of an
    entity string in the text is a gold span (longest strings first, no
    overlaps)."""
    import pyarrow.parquet as pq
    lm = _label_map("gretel_pii_en")
    t = pq.read_table(os.path.join(ROOT, path), columns=["uid", "text", "entities"]).to_pydict()
    rows = []
    for uid, text, ents in zip(t["uid"], t["text"], t["entities"]):
        cands = []
        for e in ast.literal_eval(ents):
            val = e["entity"]
            typ = next((lm[x] for x in e["types"] if x in lm), None)
            if not val or len(val) < 2:
                continue
            i = text.find(val)
            while i >= 0:
                cands.append((i, i + len(val), typ))
                i = text.find(val, i + 1)
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
        taken, gold, other = [], [], []
        for s, e, typ in cands:
            if any(s < te and ts < e for ts, te in taken):
                continue
            taken.append((s, e))
            (gold.append((s, e, typ)) if typ else other.append((s, e)))
        rows.append({"id": uid, "text": text, "gold": sorted(gold), "other": other})
        if n and len(rows) >= n:
            break
    return rows


def load_nemotron_val(path) -> list:
    """Validation documents of Nemotron-PII (2 percent by sha1(uid), the same
    split train/prepare_tagging.py held out). For threshold tuning only."""
    import pyarrow.parquet as pq
    lm = _label_map("nemotron_pii")
    t = pq.read_table(path, columns=["uid", "text", "spans"]).to_pydict()
    rows = []
    for uid, text, spans in zip(t["uid"], t["text"], t["spans"]):
        if int(hashlib.sha1(uid.encode()).hexdigest(), 16) % 50 != 0:
            continue
        gold, other = [], []
        for sp in ast.literal_eval(spans):
            if text[sp["start"]:sp["end"]] != sp["text"]:
                continue
            t_ = lm.get(sp["label"])
            (gold.append((sp["start"], sp["end"], t_)) if t_ else other.append((sp["start"], sp["end"])))
        rows.append({"id": uid, "text": text, "gold": gold, "other": other})
    return rows


class HFEngine:
    """Looks like proxy.engine_client.EngineClient (tag(), health()) but runs
    a fine-tuned Hugging Face token classifier in-process, with the same
    windowing and decode rule as the C++ encoder (train/tagging.py)."""

    def __init__(self, path: str, threads: int | None = None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path).eval()
        self.block = min(512, self.tok.model_max_length)
        self._cache: dict = {}   # text -> (probs, starts, ends): decode at several thresholds, one forward

    def health(self) -> bool:
        return True

    def tag_probs(self, text: str):
        self.tag(text)
        return self._cache[text]

    def tag(self, text: str, min_prob: float = 0.5) -> list:
        import tagging
        if text in self._cache:
            probs, starts, ends = self._cache[text]
            return tagging.decode(text, probs, starts, ends, min_prob)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        c2b, pos = [], 0
        for ch in text:
            c2b.append(pos)
            pos += len(ch.encode("utf-8"))
        c2b.append(pos)
        starts = [c2b[a] for a, _ in offs]
        ends = [c2b[b] for _, b in offs]
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id

        def logits_fn(w):
            x = self.torch.tensor([[cls] + list(w) + [sep]])
            with self.torch.no_grad():
                return self.model(input_ids=x).logits[0, 1:-1].tolist()
        probs = tagging.windowed_probs(ids, self.block - 2, logits_fn) if ids else []
        if len(self._cache) < 20000:
            self._cache[text] = (probs, starts, ends)
        return tagging.decode(text, probs, starts, ends, min_prob)
