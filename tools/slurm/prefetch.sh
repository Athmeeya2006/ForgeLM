#!/usr/bin/env bash
# LOGIN NODE ONLY: every download for cluster jobs happens here, into shared
# storage, with a sha256 recorded in $FORGE_SHARE/MANIFEST.sha256. Jobs never
# download (compute nodes have no internet).
#
#   tools/slurm/prefetch.sh micromamba                 # user-space conda (static binary)
#   tools/slurm/prefetch.sh env                        # python 3.11 env + torch + deps
#   tools/slurm/prefetch.sh hf-dataset <repo> <rev> --license-ok
#   tools/slurm/prefetch.sh hf-model   <repo> <rev> --license-ok
#   tools/slurm/prefetch.sh url <url> <name>           # any single file
#   tools/slurm/prefetch.sh verify                     # re-hash everything in the manifest
#
# env picks the PyTorch build from the driver probe (tools/slurm/probe.sbatch
# writes $FORGE_SHARE/probe/*.txt); see torch_choice in tools/slurm/env.sh.
# Hugging Face downloads need --license-ok: confirm the license allows the
# intended use (training, published weights) before fetching.
set -euo pipefail
. "$(dirname "$0")/common.sh"
mkdir -p "$FORGE_SHARE"
touch "$FORGE_MANIFEST"

record() {   # record <path under FORGE_SHARE> <source>
  local rel="$1" src="$2" h
  h="$(sha256sum "$FORGE_SHARE/$rel" | cut -d' ' -f1)"
  grep -v "  $rel  " "$FORGE_MANIFEST" > "$FORGE_MANIFEST.tmp" || true
  printf '%s  %s  %s\n' "$h" "$rel" "$src" >> "$FORGE_MANIFEST.tmp"
  mv "$FORGE_MANIFEST.tmp" "$FORGE_MANIFEST"
  echo "recorded $h  $rel"
}

need_license_ok() {
  for a in "$@"; do [ "$a" = "--license-ok" ] && return 0; done
  echo "refusing: pass --license-ok after checking the license on the dataset/model page" >&2
  exit 2
}

cmd="${1:-}"; shift || true
case "$cmd" in
  micromamba)
    # pinned release; the sha256 printed here is recorded for later verification
    ver="${MICROMAMBA_VERSION:-2.0.5-0}"
    mkdir -p "$FORGE_SHARE/bin"
    curl -fsSL -o "$FORGE_SHARE/bin/micromamba" \
      "https://github.com/mamba-org/micromamba-releases/releases/download/$ver/micromamba-linux-64"
    chmod +x "$FORGE_SHARE/bin/micromamba"
    record bin/micromamba "micromamba $ver"
    ;;
  env)
    [ -x "$FORGE_SHARE/bin/micromamba" ] || { echo "run: prefetch.sh micromamba" >&2; exit 2; }
    . "$(dirname "$0")/env.sh" --no-activate
    read -r TORCH_VER TORCH_INDEX < <(torch_choice)
    echo "torch $TORCH_VER from $TORCH_INDEX (driver: $(probe_driver))"
    export MAMBA_ROOT_PREFIX="$FORGE_SHARE/mamba"
    "$FORGE_SHARE/bin/micromamba" create -y -p "$FORGE_ENV" -c conda-forge python=3.11 pip
    "$FORGE_ENV/bin/pip" install --no-cache-dir "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
    "$FORGE_ENV/bin/pip" install --no-cache-dir -r "$FORGE_REPO/requirements.txt" huggingface_hub
    # lock files double as the hash record for the environment
    "$FORGE_SHARE/bin/micromamba" list -p "$FORGE_ENV" --explicit --md5 > "$FORGE_SHARE/env.conda.lock"
    "$FORGE_ENV/bin/pip" freeze > "$FORGE_SHARE/env.pip.lock"
    record env.conda.lock "micromamba explicit lock"
    record env.pip.lock "pip freeze (torch $TORCH_VER $TORCH_INDEX)"
    ;;
  hf-dataset|hf-model)
    repo="${1:?repo id}"; rev="${2:?revision (commit sha or tag)}"; shift 2
    need_license_ok "$@"
    kind=dataset; [ "$cmd" = hf-model ] && kind=model
    dest="hf/${repo//\//__}@$rev"
    "$FORGE_ENV/bin/python" - "$repo" "$rev" "$kind" "$FORGE_SHARE/$dest" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, kind, dest = sys.argv[1:]
snapshot_download(repo_id=repo, revision=rev, repo_type=kind, local_dir=dest)
PY
    (cd "$FORGE_SHARE" && find "$dest" -type f ! -path '*/.cache/*' | sort) | while read -r f; do
      record "$f" "hf $kind $repo@$rev"
    done
    ;;
  url)
    url="${1:?url}"; name="${2:?name}"
    mkdir -p "$FORGE_SHARE/files"
    curl -fsSL -o "$FORGE_SHARE/files/$name" "$url"
    record "files/$name" "$url"
    ;;
  verify)
    (cd "$FORGE_SHARE" && awk '{print $1"  "$2}' "$FORGE_MANIFEST" | sha256sum -c --quiet) \
      && echo "all $(wc -l < "$FORGE_MANIFEST") manifest entries verified"
    ;;
  *)
    sed -n '2,17p' "$0"; exit 2 ;;
esac
