#!/bin/bash
#SBATCH --job-name=dt007lock
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage B lock (PLAN/DT-007-EXPLAIN.md §4 item 9), written ONCE before the first real output: the sha256 of the Stage B code and
# its whole import path (scripts/dt007, attribute_heads, train_student, the hf_nocudnn shim, the imported readers, src/mistill) and of
# every input it reads (the pools' head-set files, each arm's own CodiEsp ranking and config.json, the batch files, the teacher traces'
# pack files, devX.tsv). lock.py never rewrites an existing lock.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/lock_b.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; S="$D/data/codiesp/screen"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
CODE="scripts/dt007/evidence_heads.py scripts/dt007/evidence_heads.sbatch scripts/dt007/evidence_heads_read.py scripts/dt007/lock.py scripts/dt007/read_b.sbatch
scripts/attribute_heads.py scripts/train_student.py scripts/dt005/hf_nocudnn/sitecustomize.py scripts/dt005/codiesp/codiesp_io.py
scripts/dt006/codiesp_transfer_read.py scripts/dt006/xtask_read.py scripts/dt005/screen_native.py $(ls src/mistill/*.py src/mistill/tasks/*.py)"
IN="$A/HD-S-Qwen3-4B/head_sets_contrast.json $A/DT-001/targets_mech_dtk/mech_config.json $D/data/codiesp/raw/final_dataset_v4_to_publish/dev/devX.tsv"
for B in conf b1; do IN="$IN $S/$B/manifest.jsonl $S/$B/candidates.json $S/$B/RENDER.json $S/$B/inventory.json $A/DT-005/codiesp/TR-$B/PACK.json"; done
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
for arm in $ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0; do
  f="$A/DT-006/codiesp/transfer/$arm/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$f" ] && IN="$IN $f"
  for r in DT-001 DT-000; do c="$A/$r/runs/$arm/config.json"; [ -s "$c" ] && { IN="$IN $c"; break; }; done
done
python scripts/dt007/lock.py write --out "$A/DT-007/B/LOCK.json" --repo . --code $CODE --inputs $IN --rule "PLAN/DT-007-EXPLAIN.md §4 (pre-registered 2026-11-01)"
echo "[$(date -Is)] DT007_LOCK_DONE rc=$?"
