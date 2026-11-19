"""Local RAG index: chunk, store, and retrieve (BM25, optional dense, hybrid).

The index holds RAW text (it never leaves the machine; DECISIONS.md records
the risk: anyone with read access to the index directory can read the
documents). Default location ~/.forgelm/rag/<index>/ (FORGELM_RAG_DIR
overrides), directories 0700, files 0600.

Files per index:
  chunks.jsonl   {"id", "doc_id", "source", "text"} per chunk
  dense.npy      float32 [n_chunks, d] (only when a dense embedder is set up)

Retrieval:
  bm25    pure-Python Okapi BM25 (k1 1.5, b 0.75) over lowercase word tokens
  dense   cosine similarity with an optional local embedder (proxy/rag/embed.py)
  hybrid  reciprocal rank fusion of both rankings (k = 60); falls back to
          bm25 when no dense vectors exist
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+(?:['.@-][a-z0-9]+)*")
_LOCK = threading.Lock()
RRF_K = 60


def rag_root() -> str:
    return os.environ.get("FORGELM_RAG_DIR", os.path.expanduser("~/.forgelm/rag"))


def _safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name or "") or name.startswith("."):
        raise ValueError("index name must be 1-64 chars of letters, digits, _ . -")
    return name


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[tuple[int, str]]:
    """Paragraph-aware chunks of about `size` characters with `overlap`.
    Returns (start offset, chunk text)."""
    text = text.replace("\r\n", "\n")
    if len(text) <= size:
        return [(0, text)] if text.strip() else []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind("\n\n", start + size // 2, end),
                      text.rfind(". ", start + size // 2, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end]
        if piece.strip():
            out.append((start, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


class Index:
    def __init__(self, name: str):
        self.name = _safe_name(name)
        self.dir = os.path.join(rag_root(), self.name)
        self.chunks: list[dict] = []
        self._bm25 = None
        self.dense = None
        if os.path.exists(self._p("chunks.jsonl")):
            with open(self._p("chunks.jsonl"), encoding="utf-8") as f:
                self.chunks = [json.loads(l) for l in f if l.strip()]
            if os.path.exists(self._p("dense.npy")):
                import numpy as np
                self.dense = np.load(self._p("dense.npy"))

    def _p(self, f: str) -> str:
        return os.path.join(self.dir, f)

    # ---- writing ------------------------------------------------------
    def add(self, doc_id: str, text: str, source: str = "") -> int:
        n = 0
        for off, piece in chunk_text(text):
            self.chunks.append({"id": f"{doc_id}#{off}", "doc_id": doc_id,
                                "source": source or doc_id, "text": piece})
            n += 1
        self._bm25 = None
        return n

    def save(self, embedder=None) -> None:
        with _LOCK:
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            os.chmod(rag_root(), 0o700)
            os.chmod(self.dir, 0o700)
            tmp = self._p("chunks.jsonl.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for c in self.chunks:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            os.replace(tmp, self._p("chunks.jsonl"))
            if embedder is not None:
                import numpy as np
                self.dense = embedder.embed([c["text"] for c in self.chunks])
                tmp = self._p("dense.tmp.npy")
                np.save(tmp, self.dense)
                os.chmod(tmp, 0o600)
                os.replace(tmp, self._p("dense.npy"))

    # ---- retrieval ----------------------------------------------------
    def _bm25_stats(self):
        if self._bm25 is None:
            docs = [Counter(tokenize(c["text"])) for c in self.chunks]
            df = Counter()
            for d in docs:
                df.update(d.keys())
            lens = [sum(d.values()) for d in docs]
            avg = sum(lens) / max(1, len(lens))
            self._bm25 = (docs, df, lens, avg)
        return self._bm25

    def bm25(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        docs, df, lens, avg = self._bm25_stats()
        N = len(docs)
        q = tokenize(query)
        scores = []
        for i, d in enumerate(docs):
            s = 0.0
            for t in q:
                tf = d.get(t)
                if not tf:
                    continue
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lens[i] / max(avg, 1e-9)))
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]

    def dense_search(self, query: str, embedder, k: int = 5) -> list[tuple[int, float]]:
        if self.dense is None or embedder is None or not len(self.chunks):
            return []
        qv = embedder.embed([query])[0]
        sims = self.dense @ qv
        order = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", embedder=None) -> list[dict]:
        if mode == "dense":
            ranked = self.dense_search(query, embedder, k)
        elif mode == "hybrid" and self.dense is not None and embedder is not None:
            depth = max(50, 4 * k)
            fused: dict[int, float] = {}
            for lst in (self.bm25(query, depth), self.dense_search(query, embedder, depth)):
                for rank, (i, _) in enumerate(lst):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        else:
            ranked = self.bm25(query, k)
        return [dict(self.chunks[i], score=round(s, 6)) for i, s in ranked]


def list_indexes() -> list[str]:
    root = rag_root()
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "chunks.jsonl")))


def delete_index(name: str) -> bool:
    import shutil
    d = os.path.join(rag_root(), _safe_name(name))
    if not os.path.isdir(d):
        return False
    shutil.rmtree(d)
    return True
