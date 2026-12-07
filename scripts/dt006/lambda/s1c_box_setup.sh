#!/bin/bash
# DT-006 Stage 1c, lock amendment 11: make a rented Lambda box ready for C3's training cells. Runs ON the box (user ubuntu) after
# s1c_box_prep.sh unpacked the repo at ~/mistill/repo and staged data/ + artifacts/ from AICR. Steps, each checked:
#  1) the trainer env from the UNMODIFIED cluster lock (uv; a --dry-run resolve first; proven on aarch64 2026-09-19);
#  2) the student from deepseek-ai/DeepSeek-R1-Distill-Llama-8B at the locked revision, tokenizer_config.json excluded -- the
#     three tokenizer_config files come from Explorer (the lock's template fix + tokenizer class fix);
#  3) every sha256 the lock pins for the student (2 weight shards, config, generation_config, tokenizer.json, tokenizer_config.json);
#  4) a GPU smoke (scripts/gpu_smoke.py). Then .download_ok. Prints SETUP_OK, or SETUP_FAILED <why>.
set -uo pipefail
R=/home/ubuntu/mistill; CAND=DeepSeek-R1-Distill-Llama-8B; M=$R/models/$CAND
cd $R/repo; export PATH=$HOME/.local/bin:$PATH
fail () { echo "SETUP_FAILED $*"; exit 1; }
REV=$(python3 -c "import json;print(json.load(open('PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json'))['models']['$CAND']['repo'].split('@')[1])") || fail "no revision in the lock"
echo "[$(date -Is)] setup on $(hostname) ($(uname -m)); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
if [ ! -x $R/envs/mistill/bin/python ] || ! $R/envs/mistill/bin/python -c "import torch, transformers" 2>/dev/null; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; } ; command -v uv >/dev/null || fail "uv"
  uv venv --python 3.11 $R/envs/mistill > $R/uv_venv.log 2>&1 || fail "venv (uv_venv.log)"
  U="uv pip install --python $R/envs/mistill/bin/python -r requirements.lock.cluster.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match"
  $U --dry-run > $R/uv_dry.log 2>&1 || fail "the lock does not resolve here (uv_dry.log)"
  $U > $R/uv_install.log 2>&1 || fail "install (uv_install.log)"
fi
echo "[$(date -Is)] env: $(du -sh $R/envs/mistill | cut -f1)"
$R/envs/mistill/bin/python -c "import torch, transformers; assert torch.cuda.is_available(); p = torch.cuda.get_device_properties(0); print('torch', torch.__version__, 'transformers', transformers.__version__, p.name, round(p.total_memory / 2**30, 1), 'GiB')" || fail "torch/cuda"
if [ ! -f $M/model-00002-of-000002.safetensors ]; then
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HOME=$R/hf_home $R/envs/mistill/bin/python - "$CAND" "$REV" "$M" <<'PY' || fail "download"
import sys
from huggingface_hub import snapshot_download
cand, rev, out = sys.argv[1:4]
snapshot_download(f"deepseek-ai/{cand}", revision=rev, local_dir=out, ignore_patterns=["tokenizer_config.json", "*.md", "figures/*", "LICENSE"])
PY
fi
[ -f $M/tokenizer_config.json ] && [ -f $M/tokenizer_config.orig.json ] && [ -f $M/tokenizer_config.templatefix.json ] || fail "the three Explorer tokenizer_config files are not in $M"
python3 - "$M" "$CAND" <<'PY' || fail "sha256 against the lock"
import hashlib, json, sys
m, cand = sys.argv[1:3]
L = json.load(open("PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json"))["models"][cand]
want = dict(L["weights_sha256_lfs"]); want.update({k: v.split()[0] for k, v in L["small_files_sha256"].items()})
bad = 0
for f, w in sorted(want.items()):
    h = hashlib.sha256()
    try:
        with open(f"{m}/{f}", "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    except FileNotFoundError: print("  MISSING", f); bad += 1; continue
    ok = h.hexdigest().startswith(w); bad += not ok; print(f"  {'OK ' if ok else 'BAD'} {f} {h.hexdigest()[:16]}")
sys.exit(1 if bad else 0)
PY
source slurm/site-lambda.sh && $R/envs/mistill/bin/python scripts/gpu_smoke.py > $R/gpu_smoke.log 2>&1 && grep -q SMOKE_TEST_PASSED $R/gpu_smoke.log || fail "gpu smoke (gpu_smoke.log)"
echo "deepseek-ai/$CAND@$REV; lock sha256 verified on $(hostname) $(date -Is); tokenizer_config files + SOURCE.txt from Explorer" > $M/SOURCE_LAMBDA.txt
[ -f $M/.download_ok ] || : > $M/.download_ok     # empty, as Explorer's
echo "[$(date -Is)] SETUP_OK"
