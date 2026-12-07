#!/bin/bash
# One-shot cluster environment build.
#
# Run ONLY on the login node -- compute nodes have no internet.
# Idempotent: wipes and rebuilds the venv from scratch (~25 min; uv falls back to full
# copies because its cache and the venv sit on different network filesystems).
#
# NOTE: the login node has a process reaper that kills long-running jobs. If this dies
# partway, just re-run it -- do NOT launch a second copy alongside the first, which
# corrupts the venv (torch installs partially and imports fail in confusing ways).
#
# This file is the ONLY record of how the cluster environment is built. It must live in
# git, not just on the cluster.
#
# The venv is built on DURABLE project storage, not /scratch: scratch is purged monthly
# and this rebuild is exactly the 25 minutes we do not want to pay again mid-campaign.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PROJ="${MISTILL_DURABLE:?set MISTILL_DURABLE, e.g. /projects/<group>/mistill}"
cd "$PROJ"
rm -rf envs/mistill
uv venv envs/mistill --python 3.11
source envs/mistill/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install transformers accelerate datasets pandas numpy scipy pyyaml sentencepiece
python - <<'PY'
import torch, transformers
print("INSTALL_OK torch", torch.__version__, "cuda", torch.version.cuda,
      "transformers", transformers.__version__)
PY
uv pip freeze > "$PROJ/requirements.lock.cluster.txt"
echo "SETUP_COMPLETE"
