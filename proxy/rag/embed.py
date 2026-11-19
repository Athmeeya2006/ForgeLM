"""Optional local dense embedder for RAG retrieval.

Off unless FORGELM_RAG_EMBEDDER is set; BM25 works without it. Choice
(DECISIONS.md): BAAI/bge-small-en-v1.5 (MIT, 33M parameters, 384-d, CPU
friendly). Other CPU-friendly options considered: all-MiniLM-L6-v2 (Apache
2.0, 22M, weaker retrieval) and intfloat/e5-small-v2 (MIT, 33M). Runs locally
with `transformers` (an optional extra; the firewall does not require it):
CLS pooling, L2-normalised, with bge's query instruction prefix.
"""

from __future__ import annotations

import os
from functools import lru_cache

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT = "BAAI/bge-small-en-v1.5"


class Embedder:
    def __init__(self, name: str = DEFAULT, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.name = name

    def embed(self, texts: list[str], query: bool = False, bs: int = 32):
        import numpy as np
        out = []
        for i in range(0, len(texts), bs):
            batch = [QUERY_PREFIX + t if query else t for t in texts[i:i + bs]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state[:, 0]
            h = self.torch.nn.functional.normalize(h, dim=-1)
            out.append(h.numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)


class _QueryWrapper:
    """Store.dense_search calls embed([query]); route it to query mode."""

    def __init__(self, e: Embedder):
        self.e = e

    def embed(self, texts):
        return self.e.embed(texts, query=len(texts) == 1)


@lru_cache(maxsize=1)
def get_embedder():
    name = os.environ.get("FORGELM_RAG_EMBEDDER", "")
    if not name:
        return None
    try:
        return Embedder(DEFAULT if name in ("1", "bge-small", "default") else name)
    except Exception:
        return None


def doc_embedder():
    return get_embedder()


def query_embedder():
    e = get_embedder()
    return _QueryWrapper(e) if e is not None else None
