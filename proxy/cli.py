"""Command-line entry points.

forge-redact    stdin -> stdout redaction filter (logs, files, pipes)

    kubectl logs -f deploy/api | forge-redact
    forge-redact app.log > app.scrubbed.log
    tail -F /var/log/app.log | forge-redact --profile dpdp >> scrubbed.log
    git diff | forge-redact --profile coding --style placeholder

  Runs fully offline by default (secrets + structured patterns, no model).
  Add --engine-url to use the SLM for names/addresses. Exit status is 0 on
  success, 3 with --fail-on-find when anything was redacted (CI gate:
  "this log/diff must not contain PII").

forge-firewall  start the firewall (and, if found, the C++ engine)

    forge-firewall                       # http://127.0.0.1:8080
    forge-firewall --port 9000 --policy policies/dpdp.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_policy(path):
    from . import policy as policy_mod
    if path:
        try:
            policy_mod.set_defaults(policy_mod.load_file(path))
        except policy_mod.PolicyError as e:
            print(f"forge-redact: {e}", file=sys.stderr)
            sys.exit(2)
    return policy_mod


def main_redact(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="forge-redact",
        description="Redact secrets and personal data from text streams.")
    ap.add_argument("files", nargs="*", help="input files (default: stdin)")
    ap.add_argument("--profile", default=None,
                    help="secrets_only|coding|logs|standard|dpdp|hipaa|legal|"
                         "strict (default: logs, or the policy file's)")
    ap.add_argument("--style", default=None,
                    choices=["hash", "placeholder", "pseudonym", "block"],
                    help="replacement style (default: hash)")
    ap.add_argument("--include", action="append", default=[],
                    help="extra type to redact (repeatable)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="type to leave alone (repeatable)")
    ap.add_argument("--policy", help="policy YAML file (policy-as-code)")
    ap.add_argument("--engine-url", default=os.environ.get("FORGE_ENGINE_URL"),
                    help="forge-engine URL to use the SLM for names/addresses")
    ap.add_argument("--no-json", action="store_true",
                    help="treat JSON lines as plain text")
    ap.add_argument("--stats", action="store_true",
                    help="print per-type counts to stderr at the end")
    ap.add_argument("--fail-on-find", action="store_true",
                    help="exit 3 if anything was redacted (CI gate)")
    ap.add_argument("--mapping-out",
                    help="write the restore mapping as JSON to this file "
                         "(placeholder/pseudonym/hash styles; keep it safe)")
    args = ap.parse_args(argv)

    policy_mod = _load_policy(args.policy)
    from .engine_client import EngineClient
    from .scrub import Scrubber

    spec = {}
    if args.profile or not args.policy:
        spec["profile"] = args.profile or "logs"
    if args.include:
        spec["include"] = args.include
    if args.exclude:
        spec["exclude"] = args.exclude
    style = args.style or (policy_mod.DEFAULTS.style if args.policy
                           and policy_mod.DEFAULTS.style != "placeholder"
                           else "hash")
    spec["style"] = style
    try:
        pol = policy_mod.parse(spec)
    except policy_mod.PolicyError as e:
        print(f"forge-redact: {e}", file=sys.stderr)
        return 2
    engine = EngineClient(base_url=args.engine_url) if args.engine_url else None
    sc = Scrubber(pol, engine, style=style,
                  json_mode="off" if args.no_json else "auto",
                  rotate_every=10**9 if args.mapping_out else 5000)

    out = sys.stdout
    streams = [open(f, encoding="utf-8", errors="replace") for f in args.files] \
        if args.files else [sys.stdin]
    try:
        for stream in streams:
            for line in stream:
                out.write(sc.line(line))
                out.flush()             # keep `tail -F | forge-redact` live
    except BrokenPipeError:
        # downstream closed (e.g. `| head`): exit quietly like coreutils
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:
            pass
        return 0
    except KeyboardInterrupt:
        pass
    finally:
        for s in streams:
            if s is not sys.stdin:
                s.close()

    counts = sc.counts()
    if args.mapping_out:
        fd = os.open(args.mapping_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                     0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(sc.session.mapping, f, ensure_ascii=False, indent=1)
    if args.stats:
        total = sum(counts.values())
        detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"forge-redact: {sc.lines} lines, {total} redactions"
              + (f" ({detail})" if detail else ""), file=sys.stderr)
    if args.fail_on_find and sum(counts.values()) > 0:
        return 3
    return 0


def _die_with_parent():
    """Runs in the engine child before exec: ask the kernel to SIGTERM it when
    the firewall process dies, however it dies (SIGKILL, crash, a one-file
    binary's bootloader cleanup). Without this the engine is orphaned and keeps
    serving. Linux only; elsewhere the try/finally in main_serve still applies."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except OSError:
        pass


def _find_engine():
    for cand in (os.environ.get("FORGE_ENGINE_BIN"),
                 os.path.join(_ROOT, "build", "server"),
                 shutil.which("forge-engine")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def engine_command(binary, encoder, weights, tokenizer, port):
    """forge-engine argv: the encoder (/tag, the shipped detector) when its file
    exists, the generative decoder only when its file exists ("none" otherwise)."""
    cmd = [binary, "--weights", weights if os.path.exists(weights) else "none",
           "--tokenizer", tokenizer, "--port", str(port)]
    if os.path.exists(encoder):
        cmd += ["--encoder", encoder]
    return cmd


def main_serve(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forge-firewall",
                                 description="Run the ForgeLM privacy firewall.")
    ap.add_argument("--host", default=os.environ.get("FIREWALL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("FIREWALL_PORT", "8080")))
    ap.add_argument("--policy", help="policy YAML file")
    ap.add_argument("--engine-url", default=None,
                    help="use an already running forge-engine")
    ap.add_argument("--engine-port", type=int,
                    default=int(os.environ.get("FORGE_ENGINE_PORT", "8081")))
    ap.add_argument("--encoder",
                    default=os.environ.get("FORGE_ENCODER",
                                           os.path.join(_ROOT, "weights", "encoder.bin")),
                    help="PII encoder (FLE1) served at /tag: the shipped detector")
    ap.add_argument("--weights", default=os.path.join(_ROOT, "weights", "model.bin"),
                    help="previous generative decoder (optional, TIER3_MODE=generate)")
    ap.add_argument("--tokenizer",
                    default=os.path.join(_ROOT, "weights", "tokenizer.bin"))
    ap.add_argument("--no-engine", action="store_true",
                    help="regex/secrets only, do not start the SLM engine")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    if args.policy:
        os.environ["FIREWALL_POLICY_FILE"] = os.path.abspath(args.policy)
    proc = None
    if args.engine_url:
        os.environ["ENGINE_URL"] = args.engine_url
    elif not args.no_engine:
        binary = _find_engine()
        have_enc = os.path.exists(args.encoder)
        have_dec = os.path.exists(args.weights)
        if binary and (have_enc or have_dec) and os.path.exists(args.tokenizer):
            # 4 OpenMP threads measured fastest on a 6P+4E laptop CPU
            # (BENCHMARKS.md); more threads spill onto E-cores / SMT siblings
            env = dict(os.environ)
            env.setdefault("OMP_NUM_THREADS", "4")
            cmd = engine_command(binary, args.encoder, args.weights,
                                 args.tokenizer, args.engine_port)
            if not have_enc:
                print("forge-firewall: no encoder at " + args.encoder + "; Tier 3 "
                      "falls back to the generative decoder", file=sys.stderr)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
                preexec_fn=_die_with_parent)
            os.environ["ENGINE_URL"] = f"http://127.0.0.1:{args.engine_port}"
            print(f"forge-firewall: engine {binary} on :{args.engine_port}",
                  file=sys.stderr)
            time.sleep(0.3)
        else:
            print("forge-firewall: engine binary or weights not found; "
                  "running regex/secrets tiers only", file=sys.stderr)
    if args.no_engine:
        os.environ["ENGINE_URL"] = "http://127.0.0.1:9"     # always down

    import uvicorn
    try:
        uvicorn.run("proxy.app:app", host=args.host, port=args.port,
                    workers=args.workers, log_level="info")
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main_redact())
