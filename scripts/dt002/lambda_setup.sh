#!/bin/bash
# lambda_setup.sh -- run ON a fresh Lambda x86 box (as ubuntu) to host DT-002 student-side jobs (training, evaluation,
# HD-S / M6q chains): MTU cap on the routes to xfer and AICR (bulk transfers stall on MTU-9000 boxes), AICR's pull key
# authorised, uv, the analysis env from the cluster lock, the vLLM env from the pins proven on the TR-009 box
# (vllm 0.29.0 cu129), ninja on the PATH (rule 43: without it the evaluator silently falls back to HF generate), the
# student from Hugging Face (its first shard hashed against AICR's copy). Idempotent; logs to ~/mistill/logs/setup.log.
#   scp scripts/dt002/lambda_setup.sh ubuntu@<ip>: && ssh ubuntu@<ip> 'bash lambda_setup.sh'
set -uo pipefail
R=$HOME/mistill; mkdir -p "$R"/{models,data/mimic4,artifacts,envs,hf_home,slurmlogs,logs}; exec >> "$R/logs/setup.log" 2>&1
echo "== setup $(date -Is) on $(hostname)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
lscpu | grep -E "Model name|^CPU\(s\)"; python3 -c "import time;t=time.time();s=0
for i in range(10_000_000): s+=i*i
print(f'1-core loop {time.time()-t:.2f}s')"
for ip in ${XFER_ROUTE_IPS}; do R0=$(ip route get $ip | head -1); GW=$(echo $R0 | sed -n 's/.* via \([^ ]*\).*/\1/p'); DEV=$(echo $R0 | sed -n 's/.* dev \([^ ]*\).*/\1/p')
  [ -n "$GW" ] && sudo ip route replace $ip/32 via $GW dev $DEV mtu lock 1500; done
grep -q aicr-to-lambda ~/.ssh/authorized_keys || echo "${AICR_TO_LAMBDA_PUBKEY:?set AICR_TO_LAMBDA_PUBKEY (see slurm/site.example.sh)}" >> ~/.ssh/authorized_keys
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
command -v hf >/dev/null || uv tool install -q "huggingface_hub[cli]"
cd "$R"
[ -d models/Qwen3-4B ] || hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
echo "Qwen3-4B shard-1 sha16 $(sha256sum models/Qwen3-4B/model-00001-of-00003.safetensors | cut -c1-16) (AICR: 328a91d3122359d5)"
if [ ! -x envs/mistill/bin/python ]; then uv venv --python 3.11 envs/mistill && uv pip install --python envs/mistill/bin/python -r repo/requirements.lock.cluster.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match; fi
if [ ! -x envs/opd/bin/python ]; then uv venv --python 3.11 envs/opd && uv pip install --python envs/opd/bin/python \
  "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" "torch==2.13.0+cu129" \
  "flashinfer-python==0.6.18" "transformers==5.17.0" psutil ninja --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match; fi
[ -x envs/opd/bin/ninja ] && sudo ln -sf "$R/envs/opd/bin/ninja" /usr/local/bin/ninja
echo "ninja: $(command -v ninja) $(ninja --version 2>/dev/null)"
envs/mistill/bin/python -c "import torch,transformers;print('mistill env torch',torch.__version__,'transformers',transformers.__version__,'cuda',torch.cuda.is_available())"
envs/opd/bin/python -c "import vllm,torch;print('opd env vllm',vllm.__version__,'torch',torch.__version__,'gpus',torch.cuda.device_count())" 2>&1 | tail -1
echo "SETUP_DONE $(date -Is)"
