#!/usr/bin/env bash
# Resumably stage a HF model onto durable storage from the login node.
#
# Compute nodes have no internet, so staging must happen on the login node -- which
# runs a process reaper that has already killed a tmux server twice and a 28 GB rsync
# at 396 MB. `hf download` writes .incomplete chunks under .cache/huggingface/download
# and resumes from them, so a reap costs the in-flight chunk, not the bytes already
# fetched. This wraps that in a retry loop and verifies completion properly.
#
#   scripts/stage_model.sh Qwen/Qwen3-32B /projects/<grp>/mistill/models/Qwen3-32B
#
# NEVER runs two downloads into the same directory: concurrent writers are what
# corrupted the venv earlier in this project. If a download is already running for this
# destination, the script waits for it rather than starting a second one.
set -uo pipefail

REPO="${1:?usage: stage_model.sh <hf-repo> <dest-dir>}"
DEST="${2:?usage: stage_model.sh <hf-repo> <dest-dir>}"
MAX_TRIES="${MAX_TRIES:-100}"

complete() {
  local d="$1"
  [ -f "$d/config.json" ] || return 1
  [ -f "$d/model.safetensors.index.json" ] || return 1
  # every shard named in the index must be present, and nothing still in flight
  python3 - "$d" <<'PY' || return 1
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
idx = json.loads((d / "model.safetensors.index.json").read_text())
want = set(idx["weight_map"].values())
missing = [w for w in want if not (d / w).exists()]
inflight = list((d / ".cache/huggingface/download").rglob("*.incomplete"))
if missing:
    print(f"missing {len(missing)}/{len(want)} shards", file=sys.stderr); sys.exit(1)
if inflight:
    print(f"{len(inflight)} chunks still in flight", file=sys.stderr); sys.exit(1)
print(f"all {len(want)} shards present")
PY
}

for try in $(seq 1 "$MAX_TRIES"); do
  if complete "$DEST"; then
    echo "[$(date -Is)] $REPO staged at $DEST"
    du -sh "$DEST"
    exit 0
  fi
  # do not race an existing downloader for this destination
  if pgrep -u "$USER" -f "hf download .*$DEST" > /dev/null; then
    echo "[$(date -Is)] download already running for $DEST; waiting"
    sleep 30
    continue
  fi
  echo "[$(date -Is)] attempt $try: $(du -sh "$DEST" 2>/dev/null | cut -f1) so far"
  hf download "$REPO" --local-dir "$DEST" >> "${DEST%/*}/dl_$(basename "$DEST").log" 2>&1
  sleep 5
done
echo "[$(date -Is)] gave up after $MAX_TRIES attempts" >&2
exit 1
