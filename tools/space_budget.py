"""Space budget (Phase 12): measure, never estimate.

Reports, for the model actually in weights/:
  * parameter count (from the FLM2 header and file size)
  * model.bin and tokenizer.bin size on disk
  * int4 weight footprint (engine's own count, --quant <group>)
  * forge-engine resident memory: idle, and peak under N concurrent
    /generate requests, for float32 and int4
and checks them against the budget (int4 weights <= 15 MiB, engine peak RSS
<= 128 MiB). Appends a row to BENCHMARKS.md with --record.

    python tools/space_budget.py [--record]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET_INT4_MIB = 15.0
BUDGET_RSS_MIB = 128.0
PROMPT = "<|input|>Contact Priya Sharma at +91 98765 43210 about invoice 224.<|redact|>"


def mib(n):
    return n / (1024 * 1024)


def header(path):
    with open(path, "rb") as f:
        raw = f.read(44)
    magic = raw[:4].decode()
    vals = struct.unpack("<9i", raw[4:40])
    keys = ["version", "vocab_size", "n_layer", "n_head", "n_embd",
            "block_size", "ffn_hidden", "tie_embeddings", "_"]
    h = dict(zip(keys, vals))
    h["magic"] = magic
    return h


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def proc_mem(pid):
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "VmHWM")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) * 1024
    return out


def post(port, body, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def measure(binary, weights, tok, port, quant, conc):
    args = [binary, "--weights", weights, "--tokenizer", tok, "--port", str(port)]
    if quant:
        args += ["--quant", str(quant)]
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    try:
        body = {"prompt": PROMPT, "max_tokens": 64, "greedy": True,
                "stop": ["<|endoftext|>"]}
        for _ in range(100):
            try:
                post(port, dict(body, max_tokens=1), timeout=2)
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("engine did not come up")
        idle = proc_mem(p.pid)["VmRSS"]
        with concurrent.futures.ThreadPoolExecutor(conc) as ex:
            list(ex.map(lambda _: post(port, body), range(conc * 4)))
        m = proc_mem(p.pid)
        return {"idle_rss": idle, "peak_rss": m["VmHWM"]}
    finally:
        p.terminate()
        try:
            out, _ = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def engine_weight_bytes(quant_eval, weights, group):
    """(dense KiB, int4 KiB) of the quantized matrices, as the engine itself
    counts them (Model::dense_weight_bytes / quant_weight_bytes), read from
    quant_eval's report. A tiny data file keeps its perplexity pass short."""
    import re
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("Contact Priya Sharma at +91 98765 43210 about invoice 224. " * 8)
        data = f.name
    try:
        out = subprocess.run([quant_eval, "--weights", weights, "--data", data,
                              "--group", str(group)], capture_output=True,
                             encoding="utf-8", errors="replace",
                             timeout=600).stdout
    finally:
        os.unlink(data)
    m = re.search(r"dense weights\s+float=([\d.]+) KiB\s+int4=([\d.]+) KiB", out)
    if not m:
        raise RuntimeError("could not parse quant_eval output:\n" + out)
    return float(m.group(1)), float(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights/model.bin"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "weights/tokenizer.bin"))
    ap.add_argument("--binary", default=os.path.join(ROOT, "build/server"))
    ap.add_argument("--quant-eval", default=os.path.join(ROOT, "build/quant_eval"))
    ap.add_argument("--group", type=int, default=32,
                    help="int4 group size; must divide n_embd and ffn_hidden "
                         "(288 and 768 for configs/slm.yaml: 16/32/48/96)")
    ap.add_argument("--port", type=int, default=18555)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--record", action="store_true",
                    help="append the result row to BENCHMARKS.md")
    args = ap.parse_args()

    h = header(args.weights)
    size = os.path.getsize(args.weights)
    params = (size - 256) // 4
    dense_kib, int4_kib = engine_weight_bytes(args.quant_eval, args.weights,
                                              args.group)
    f32 = measure(args.binary, args.weights, args.tokenizer, args.port, 0,
                  args.concurrency)
    q4 = measure(args.binary, args.weights, args.tokenizer, args.port + 1, args.group,
                 args.concurrency)

    res = {
        "date": datetime.date.today().isoformat(),
        "cpu": cpu_model(),
        "arch": f"L{h['n_layer']} C{h['n_embd']} H{h['ffn_hidden']} V{h['vocab_size']} T{h['block_size']}",
        "params_m": round(params / 1e6, 2),
        "model_bin_mib": round(mib(size), 2),
        "tokenizer_kib": round(os.path.getsize(args.tokenizer) / 1024, 1),
        "dense_weights_mib": round(dense_kib / 1024, 2),
        "int4_weights_mib": round(int4_kib / 1024, 2),
        "rss_f32_idle_mib": round(mib(f32["idle_rss"]), 1),
        "rss_f32_peak_mib": round(mib(f32["peak_rss"]), 1),
        "rss_int4_idle_mib": round(mib(q4["idle_rss"]), 1),
        "rss_int4_peak_mib": round(mib(q4["peak_rss"]), 1),
        "concurrency": args.concurrency,
        "int4_group": args.group,
    }
    res["budget_int4_ok"] = res["int4_weights_mib"] <= BUDGET_INT4_MIB
    res["budget_rss_ok"] = res["rss_int4_peak_mib"] <= BUDGET_RSS_MIB
    print(json.dumps(res, indent=1))

    if args.record:
        row = (f"| {res['date']} | space budget | {res['cpu']} | {res['arch']} | "
               f"{res['params_m']}M params | model.bin {res['model_bin_mib']} MiB, "
               f"int4 weights {res['int4_weights_mib']} MiB | engine RSS f32 "
               f"{res['rss_f32_idle_mib']}/{res['rss_f32_peak_mib']} MiB, int4 "
               f"{res['rss_int4_idle_mib']}/{res['rss_int4_peak_mib']} MiB "
               f"(idle/peak @ {res['concurrency']} concurrent) | "
               f"`python tools/space_budget.py` |\n")
        with open(os.path.join(ROOT, "BENCHMARKS.md"), "a") as f:
            f.write("\n" + row)
    return 0 if res["budget_int4_ok"] and res["budget_rss_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
