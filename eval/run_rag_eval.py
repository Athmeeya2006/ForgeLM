"""Privacy-preserving RAG evaluation (Phase 3).

    python eval/run_rag_eval.py --engine-url http://127.0.0.1:18101 \
        [--llm-url http://gnodeXX:8090 --llm-model qwen2.5-7b-instruct] [--embedder]

Corpus: tools/rag/gen_corpus.py output in data/rag/.

1. Leakage (no LLM needed): every question goes through /v1/rag/query with a
   local recording provider as the upstream; each upstream payload is searched
   for every original PII string of the corpus (and, separately, for first and
   last names of 4+ characters). Both styles, placeholder and pseudonym.
2. Retrieval: recall@1/3/5 of the gold document for bm25, dense and hybrid.
3. Cost of privacy (needs --llm-url): answer accuracy with the same upstream
   model for (a) no redaction (raw context sent directly), (b) placeholders,
   (c) pseudonyms. An answer is correct when the normalised gold string is
   contained in the normalised answer (digits-only comparison for phones).

Writes results/rag.json and results/rag.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class Recorder:
    """Local fake provider: records each request body, answers with a fixed
    string (leakage pass) or forwards to a real LLM (accuracy pass)."""

    def __init__(self, forward_url=None, model=None):
        self.bodies, self.forward_url, self.model = [], forward_url, model
        self.answers = []
        rec = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                rec.bodies.append(raw.decode("utf-8", "replace"))
                if rec.forward_url:
                    body = json.loads(raw)
                    if rec.model:
                        body["model"] = rec.model
                    import httpx
                    r = httpx.post(rec.forward_url.rstrip("/") + "/v1/chat/completions",
                                   json=body, timeout=300)
                    data, code = r.content, r.status_code
                    try:
                        rec.answers.append(json.loads(data)["choices"][0]["message"]["content"])
                    except Exception:
                        rec.answers.append(None)
                else:
                    data = json.dumps({"choices": [{"index": 0, "message": {
                        "role": "assistant", "content": "ok"}}]}).encode()
                    code = 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def correct(answer, gold, kind):
    if kind == "phone":
        return re.sub(r"\D", "", gold) in re.sub(r"\D", "", answer)
    return norm(gold) in norm(answer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/rag")
    ap.add_argument("--engine-url", default=None)
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="local")
    ap.add_argument("--embedder", action="store_true", help="enable bge-small dense retrieval")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--out", default="results/rag")
    ap.add_argument("--skip-leakage", action="store_true", help="only retrieval + accuracy (diagnostic reruns)")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp()
    os.environ["FORGELM_RAG_DIR"] = tmp
    if args.embedder:
        os.environ["FORGELM_RAG_EMBEDDER"] = "bge-small"
    from fastapi.testclient import TestClient
    import proxy.app as A
    from proxy.engine_client import EngineClient
    from proxy.rag import api as rag_api
    from proxy.rag import embed, store
    A.engine = EngineClient(base_url=args.engine_url, timeout_s=60) if args.engine_url else None
    A.settings.tier3_mode = "tag"
    c = TestClient(A.app)

    docs = [json.loads(l) for l in open(os.path.join(args.corpus, "docs.jsonl"))]
    qs = [json.loads(l) for l in open(os.path.join(args.corpus, "questions.jsonl"))]
    if args.max_questions:
        qs = qs[: args.max_questions]
    truth = json.load(open(os.path.join(args.corpus, "truth.json")))
    pii = truth["pii"]
    frags = sorted({w for p in truth["people"] for w in (p["first"], p["last"]) if len(w) >= 4})
    r = c.post("/v1/rag/index", json={"index": "eval", "documents": [
        {"id": d["id"], "text": d["text"]} for d in docs]})
    assert r.status_code == 200, r.text
    res = {"corpus": {"docs": len(docs), "questions": len(qs), "pii_strings": len(pii)},
           "engine": args.engine_url or "regex only", "k": args.k}

    # ---- 1. leakage ----
    rec = Recorder()
    A.settings.upstream_base_url = rec.url
    leak = {}
    for style in (() if args.skip_leakage else ("placeholder", "pseudonym")):
        rec.bodies.clear()
        n_full = n_frag = n_q_leak = 0
        examples = []
        for q in qs:
            before = len(rec.bodies)
            c.post("/v1/rag/query", json={"index": "eval", "question": q["question"],
                                         "k": args.k, "style": style, "retrieval": "bm25"})
            for b in rec.bodies[before:]:
                body = json.loads(b)
                text = "\n".join(m["content"] for m in body["messages"])
                full = [v for v in pii if v in text]
                fr = [w for w in frags if re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text)]
                n_full += len(full)
                n_frag += len(fr)
                n_q_leak += bool(full)
                if full:
                    examples.append({"q": q["id"], "question": q["question"], "leaked": full})
        leak[style] = {"payloads": len(rec.bodies), "pii_strings_leaked": n_full,
                       "questions_with_leak": n_q_leak, "name_fragments_seen": n_frag,
                       "examples": examples}
        print(f"leakage {style}: {n_full} PII strings in {len(rec.bodies)} payloads "
              f"({n_q_leak} questions); name fragments {n_frag}", flush=True)
    res["leakage"] = leak
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)   # leakage saved before the long passes

    # ---- 2. retrieval ----
    idx = store.Index("eval")
    qe = embed.query_embedder()
    retr = {}
    for mode in ("bm25", "dense", "hybrid"):
        if mode != "bm25" and (qe is None or idx.dense is None):
            retr[mode] = None
            continue
        hits = {1: 0, 3: 0, 5: 0}
        for q in qs:
            got = [h["doc_id"] for h in idx.search(q["question"], 5, mode, qe)]
            for k in hits:
                hits[k] += q["gold_doc"] in got[:k]
        retr[mode] = {f"recall@{k}": v / len(qs) for k, v in hits.items()}
        print(f"retrieval {mode}: {retr[mode]}", flush=True)
    res["retrieval"] = retr
    # the accuracy pass uses the retrieval method with the best measured recall@k
    rk = "recall@1" if args.k <= 1 else "recall@3" if args.k <= 3 else "recall@5"
    best_mode = max((m for m, v in retr.items() if v), key=lambda m: (retr[m][rk], m == "bm25"))
    print(f"accuracy pass uses {best_mode} (best {rk})", flush=True)

    # ---- 3. cost of privacy ----
    records = []
    if args.llm_url:
        acc = {}
        fwd = Recorder(forward_url=args.llm_url, model=args.llm_model)
        A.settings.upstream_base_url = fwd.url
        import httpx
        for cond in ("none", "placeholder", "pseudonym"):
            ok = n = 0
            by_kind = {}
            t0 = time.time()
            for q in qs:
                if cond == "none":
                    hits = idx.search(q["question"], args.k, best_mode, qe)
                    msgs = rag_api.build_messages(q["question"], [h["text"] for h in hits])
                    rr = httpx.post(args.llm_url.rstrip("/") + "/v1/chat/completions", timeout=300,
                                    json={"model": args.llm_model, "messages": msgs, "temperature": 0})
                    ans = rr.json()["choices"][0]["message"]["content"] or ""
                else:
                    rr = c.post("/v1/rag/query", json={"index": "eval", "question": q["question"],
                                                      "k": args.k, "style": cond,
                                                      "retrieval": best_mode})
                    ans = rr.json().get("answer", "") if rr.status_code == 200 else ""
                good = correct(ans, q["answer"], q["answer_kind"])
                if cond != "none":
                    raw_ans = fwd.answers[-1] if fwd.answers else None
                    user_msg = json.loads(fwd.bodies[-1])["messages"][-1]["content"] if fwd.bodies else ""
                else:
                    raw_ans, user_msg = ans, ""
                records.append({"cond": cond, "q": q["id"], "kind": q["answer_kind"],
                                "about_person": q["about_person"], "question": q["question"],
                                "gold": q["answer"], "upstream_answer": raw_ans, "answer": ans,
                                "correct": bool(good),
                                "redacted_question": user_msg.rsplit("Question:", 1)[-1].strip()[:300]})
                ok += good
                n += 1
                bk = by_kind.setdefault("person" if q["about_person"] else "other", [0, 0])
                bk[0] += good
                bk[1] += 1
            acc[cond] = {"accuracy": ok / n, "n": n, "seconds": round(time.time() - t0),
                         "about_person": by_kind.get("person", [0, 1])[0] / max(1, by_kind.get("person", [0, 1])[1]),
                         "other": by_kind.get("other", [0, 1])[0] / max(1, by_kind.get("other", [0, 1])[1])}
            print(f"accuracy {cond}: {acc[cond]}", flush=True)
        res["accuracy"] = {"model": args.llm_model, "retrieval": best_mode, "conditions": acc}
        json.dump(records, open(args.out + "_answers.json", "w"), indent=1, ensure_ascii=False)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    L = ["# Privacy-preserving RAG evaluation", "",
         "Generated by `eval/run_rag_eval.py` on the synthetic corpus from "
         "`tools/rag/gen_corpus.py --seed 7`. Detector: " + res["engine"] + ".", "",
         f"Corpus: {len(docs)} documents, {len(qs)} questions, {len(pii)} distinct PII strings.", "",
         "## Leakage (every upstream payload captured by a local fake provider)", "",
         "| Style | Payloads | PII strings leaked | Questions with a leak | First/last-name fragments seen |",
         "|---|---|---|---|---|"]
    for s, v in leak.items():
        L.append(f"| {s} | {v['payloads']} | {v['pii_strings_leaked']} | {v['questions_with_leak']} | "
                 f"{v['name_fragments_seen']} |")
    L += ["", "Name fragments are first or last names of 4+ characters of the corpus's people appearing "
          "anywhere in the payload (an upper bound on partial-name leakage). In pseudonym style the "
          "substitutes are realistic names drawn from similar pools, so fragments there mostly count "
          "fake names that coincide with real ones and do not measure leakage.", "",
          "## Retrieval (gold document in top k)", "", "| Method | R@1 | R@3 | R@5 |", "|---|---|---|---|"]
    for m, v in retr.items():
        L.append(f"| {m} | " + (" | ".join(f"{v[f'recall@{k}']:.3f}" for k in (1, 3, 5))
                                if v else "not run (no embedder) | | ") + " |")
    if "accuracy" in res:
        a = res["accuracy"]
        L += ["", f"## Cost of privacy (upstream model: {a['model']}, retrieval {a['retrieval']}, k={args.k})", "",
              "| Condition | Accuracy | Person questions | Other questions | n |", "|---|---|---|---|---|"]
        for cnd, v in a["conditions"].items():
            L.append(f"| {cnd} | {v['accuracy']:.3f} | {v['about_person']:.3f} | {v['other']:.3f} | {v['n']} |")
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print(f"wrote {args.out}.md/json")


if __name__ == "__main__":
    main()
