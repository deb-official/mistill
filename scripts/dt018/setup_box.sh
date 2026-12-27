#!/bin/bash
set -euo pipefail
R=$HOME/mistill
mkdir -p "$R"/{envs,hf_home,logs,slurmlogs}
exec >> "$R/logs/setup.log" 2>&1
echo "SETUP_START $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
cd "$R"
if [ ! -x envs/mistill/bin/python ]; then
  uv venv --python 3.11 envs/mistill
  uv pip install --python envs/mistill/bin/python -r repo/requirements.lock.cluster.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
fi
envs/mistill/bin/python -c 'import torch,transformers; print("torch",torch.__version__,"transformers",transformers.__version__,"cuda",torch.cuda.is_available())'
echo "SETUP_DONE $(date -Is)"
