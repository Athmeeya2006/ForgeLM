"""Download the third-party PII datasets at pinned revisions and hash them.

    python tools/fetch_datasets.py            # download what is missing
    python tools/fetch_datasets.py --verify   # re-hash, fail on mismatch

Files land in data/external/<name>/ (gitignored). Every file's sha256 is
written to data/external/MANIFEST.json, which tools/write_splits.py copies into
results/SPLITS.md. Licenses were checked on 2026-11-19 (see DECISIONS.md):

  nvidia/Nemotron-PII               CC BY 4.0   TRAINING (attribution in README)
  gretelai/gretel-pii-masking-en-v1 Apache 2.0  EVAL ONLY (second external test)
  ai4privacy/pii-masking-400k       custom, non-commercial academic use, no
                                    derivative works without a license: EVAL
                                    ONLY (eval/run_external.py fetches its 1,000
                                    frozen validation rows; never trained on)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "external"

DATASETS = {
    "nemotron_pii": {
        "repo": "nvidia/Nemotron-PII",
        "rev": "b70ffaf5ff39",          # resolved to the full sha below at fetch
        "files": ["data/train-00000-of-00001.parquet",
                  "data/test-00000-of-00001.parquet"],
        "license": "CC BY 4.0", "use": "train (+ its own test split unused)",
    },
    "gretel_pii_en": {
        "repo": "gretelai/gretel-pii-masking-en-v1",
        "rev": "e06eb1499ca8",
        "files": ["data/test-00000-of-00001.parquet"],
        "license": "Apache 2.0", "use": "external test only",
    },
}


def full_sha(repo: str, short: str) -> str:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}") as r:
        sha = json.load(r)["sha"]
    if not sha.startswith(short):
        sys.exit(f"{repo}: main is now {sha[:12]}, pinned {short}; update the pin deliberately")
    return sha


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_into(out: Path, man: dict, only):
    """Download manifest entries into `out`, verifying each sha256."""
    for key, m in man.items():
        name = key.split("/")[0]
        if only and name not in only.split(","):
            continue
        dest = out / key
        if dest.exists() and sha256(dest) == m["sha256"]:
            print(f"have {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{m['repo']}/resolve/{m['revision']}/{m['file']}"
        urllib.request.urlretrieve(url, dest)
        got = sha256(dest)
        if got != m["sha256"]:
            dest.unlink()
            sys.exit(f"sha256 mismatch for {key}: {got}")
        print(f"got  {dest} (sha256 verified)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None,
                    help="download into this dir instead (e.g. a job's local SSD), "
                         "verifying sha256 against the tracked-in-repo manifest")
    ap.add_argument("--only", default=None, help="comma list of dataset names")
    args = ap.parse_args()
    man_path = OUT / "MANIFEST.json"
    if args.out:
        return fetch_into(Path(args.out), json.loads(man_path.read_text()), args.only)
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    for name, d in DATASETS.items():
        for f in d["files"]:
            dest = OUT / name / Path(f).name
            key = f"{name}/{Path(f).name}"
            if args.verify:
                ok = dest.exists() and sha256(dest) == man.get(key, {}).get("sha256")
                print(f"{'ok  ' if ok else 'FAIL'} {key}")
                if not ok:
                    sys.exit(1)
                continue
            if dest.exists() and key in man:
                print(f"have {key}")
                continue
            rev = full_sha(d["repo"], d["rev"])
            url = f"https://huggingface.co/datasets/{d['repo']}/resolve/{rev}/{f}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"get  {url}")
            urllib.request.urlretrieve(url, dest)
            man[key] = {"repo": d["repo"], "revision": rev, "file": f,
                        "license": d["license"], "use": d["use"],
                        "bytes": dest.stat().st_size, "sha256": sha256(dest)}
            man_path.write_text(json.dumps(man, indent=2) + "\n")
    print(f"manifest: {man_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
