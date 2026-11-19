#!/usr/bin/env bash
# Download the published model weights from a GitHub Release and verify them.
#
#   bash tools/fetch_weights.sh              # into weights/, fail on any error
#   bash tools/fetch_weights.sh --optional   # missing release -> warn, exit 0
#   bash tools/fetch_weights.sh --force      # replace local files that differ
#
# Files and their sha256 values are listed in the tracked weights.sha256. A
# download whose hash does not match is deleted and the script fails, in every
# mode. Existing local files that already match are kept; local files that
# differ (your own training run) are left alone unless --force is given.
#
# Env: FORGELM_REPO (default Athmeeya2006/ForgeLM), FORGELM_WEIGHTS_TAG
# (default: the tag named in weights.sha256), WEIGHTS_DIR (default weights),
# FORGELM_WEIGHTS_URL (a mirror base URL, overrides repo and tag).
set -euo pipefail
cd "$(dirname "$0")/.."

OPTIONAL=0; FORCE=0
for a in "$@"; do
  case "$a" in
    --optional) OPTIONAL=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done

MANIFEST=weights.sha256
[ -f "$MANIFEST" ] || { echo "missing $MANIFEST" >&2; exit 2; }
REPO="${FORGELM_REPO:-Athmeeya2006/ForgeLM}"
TAG="${FORGELM_WEIGHTS_TAG:-$(sed -n 's/^# tag: *//p' "$MANIFEST" | head -1)}"
[ -n "$TAG" ] || { echo "no '# tag:' line in $MANIFEST" >&2; exit 2; }
DIR="${WEIGHTS_DIR:-weights}"
BASE="${FORGELM_WEIGHTS_URL:-https://github.com/$REPO/releases/download/$TAG}"
mkdir -p "$DIR"

sha() { sha256sum "$1" | cut -d' ' -f1; }

status=0
while read -r want name; do
  case "$want" in ''|\#*) continue ;; esac
  dest="$DIR/$name"
  if [ -f "$dest" ]; then
    if [ "$(sha "$dest")" = "$want" ]; then
      echo "ok       $dest (sha256 matches)"; continue
    elif [ "$FORCE" = 0 ]; then
      echo "keep     $dest (differs from release $TAG; --force to replace)"; continue
    fi
  fi
  tmp="$dest.part"
  if ! curl -fsSL --retry 3 -o "$tmp" "$BASE/$name"; then
    rm -f "$tmp"
    if [ "$OPTIONAL" = 1 ]; then
      echo "skip     $name: not downloadable from $BASE (regex + secrets mode)"; continue
    fi
    echo "FAIL     $name: download from $BASE failed" >&2; status=1; continue
  fi
  got="$(sha "$tmp")"
  if [ "$got" != "$want" ]; then
    rm -f "$tmp"
    echo "FAIL     $name: sha256 $got != expected $want (deleted)" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "fetched  $dest (sha256 verified, release $TAG)"
done < "$MANIFEST"
exit $status
