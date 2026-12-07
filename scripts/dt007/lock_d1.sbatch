#!/bin/bash
#SBATCH --job-name=dt007lockD1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage D1 lock (PLAN/DT-007-EXPLAIN.md §6a item 9), written ONCE before any D1 output: the sha256 of the D1 code and its whole
# import path and of every input -- the author's THRESHOLDS.json (placed first), the test250 batch files, the teacher's test250 pack,
# testX.tsv, the pools' head-set files, each arm's own CodiEsp ranking (the no-window one from B2) and config.json.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/lock_d1.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; S="$D/data/codiesp/screen/test250"; R="$A/DT-007/D1"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
[ -s "$R/THRESHOLDS.json" ] && cmp -s "$R/THRESHOLDS.json" PLAN/locks/DT-007-D1-THRESHOLDS.json || { echo "[$(date -Is)] THRESHOLDS missing or differ from PLAN/locks: not locking"; exit 2; }
NW="$A/DT-007/B2/own_rank/Qwen3-4B__mech_nowindow_t1__s0/HD-rank-b0/head_sets_contrast_trace.json"
CODE="scripts/dt007/evidence_delete.py scripts/dt007/evidence_delete.sbatch scripts/dt007/evidence_delete_read.py scripts/dt007/read_d1.sbatch scripts/dt007/lock.py
scripts/dt007/evidence_heads.py scripts/dt007/evidence_heads_read.py scripts/evidence_edit.py scripts/prose_locus.py scripts/attribute_heads.py scripts/knockin_bins.py
scripts/train_student.py scripts/dt005/hf_nocudnn/sitecustomize.py scripts/dt005/codiesp/codiesp_io.py scripts/dt006/codiesp_transfer_read.py scripts/dt006/xtask_read.py
scripts/dt005/screen_native.py PLAN/locks/DT-007-D1-THRESHOLDS.json $(ls src/mistill/*.py src/mistill/tasks/*.py)"
IN="$R/THRESHOLDS.json $A/HD-S-Qwen3-4B/head_sets_contrast.json $A/DT-001/targets_mech_dtk/mech_config.json $D/data/codiesp/raw/final_dataset_v4_to_publish/test/testX.tsv
$S/manifest.jsonl $S/candidates.json $S/RENDER.json $S/inventory.json $A/DT-006/codiesp/transfer/teacher/GEN-test250/PACK.json $NW"
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
for arm in $ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0; do
  f="$A/DT-006/codiesp/transfer/$arm/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$f" ] && IN="$IN $f"
  for r in DT-001 DT-000; do c="$A/$r/runs/$arm/config.json"; [ -s "$c" ] && { IN="$IN $c"; break; }; done
done
python scripts/dt007/lock.py write --out "$R/LOCK.json" --repo . --code $CODE --inputs $IN --rule "PLAN/DT-007-EXPLAIN.md §6a (pre-registered 2026-11-01 14:27 EST)"
echo "[$(date -Is)] DT007_LOCKD1_DONE rc=$?"
