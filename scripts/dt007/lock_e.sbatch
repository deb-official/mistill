#!/bin/bash
#SBATCH --job-name=dt007lockE
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage E lock (PLAN/DT-007-EXPLAIN.md §7 item 8), written ONCE before any E-B2 / E-D1 output: the sha256 of the E code and its
# whole import path and of every input -- the author's D1 THRESHOLDS.json (copied first, equal to PLAN/locks), the MDACE set (manifest,
# evidence, inventory, retrieval, build card; every prompt.txt and note.txt), the teacher's MDACE pack (every trace.txt, gen_meta,
# PACK_SUMMARY), the pools' head-set files (the supervised pool, each arm's in-domain own ranking and its CodiEsp one), configs, the
# teacher's mech_config.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/lock_e.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; S="$D/data/mimic3/mdace/k"; R="$A/DT-007/E"; T="$R/teacher/GEN-mdace"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
umask 077; mkdir -p "$R/D1"
[ -e "$R/D1/THRESHOLDS.json" ] || cp PLAN/locks/DT-007-D1-THRESHOLDS.json "$R/D1/THRESHOLDS.json"
cmp -s "$R/D1/THRESHOLDS.json" PLAN/locks/DT-007-D1-THRESHOLDS.json || { echo "[$(date -Is)] THRESHOLDS differ from PLAN/locks: not locking"; exit 2; }
[ -s "$T/PACK_SUMMARY.json" ] || { echo "[$(date -Is)] no teacher pack: not locking"; exit 2; }
CODE="scripts/dt007/mdace_evidence_heads.py scripts/dt007/mdace_evidence_delete.py scripts/dt007/mdace_io.py scripts/dt007/mdace_read.py scripts/dt007/mdace_e.sbatch
scripts/dt007/read_e.sbatch scripts/dt007/lock_e.sbatch scripts/dt007/lock.py scripts/dt007/mdace_build.py scripts/dt007/mdace_extract.py scripts/dt007/mdace_prep.sbatch
scripts/dt007/mdace_gen.sbatch scripts/dt007/evidence_heads.py scripts/dt007/evidence_delete.py scripts/dt007/evidence_heads_read.py scripts/dt007/evidence_heads_b2_read.py
scripts/dt007/evidence_delete_read.py scripts/evidence_edit.py scripts/prose_locus.py scripts/attribute_heads.py scripts/knockin_bins.py scripts/train_student.py
scripts/pilot_teacher_mimic.py scripts/build_mimic_shortlist_set.py scripts/mimic_retriever.py scripts/vllm_generate.py scripts/dt002/tr009_pack.py
scripts/dt005/hf_nocudnn/sitecustomize.py scripts/dt005/codiesp/codiesp_io.py scripts/dt006/codiesp_transfer_read.py scripts/dt006/xtask_read.py
scripts/dt005/screen_native.py PLAN/locks/DT-007-D1-THRESHOLDS.json $(ls src/mistill/*.py src/mistill/tasks/*.py)"
IN="$R/D1/THRESHOLDS.json $A/HD-S-Qwen3-4B/head_sets_contrast.json $A/DT-001/targets_mech_dtk/mech_config.json
$S/manifest.jsonl $S/evidence.json $S/inventory.json $S/retrieval.json $S/BUILD.json $T/PACK_SUMMARY.json $T/gen_meta.jsonl"
for ex in $(python -c "import json,sys; [print(json.loads(l)['example_id']) for l in open(sys.argv[1])]" "$S/manifest.jsonl"); do
  IN="$IN $S/$ex/prompt.txt $S/$ex/note.txt"; [ -s "$T/examples/$ex/trace.txt" ] && IN="$IN $T/examples/$ex/trace.txt"
done
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
for arm in $ARMS Qwen3-4B__mech_nowindow_t1__s0; do
  f="$A/HD-S-Qwen3-4B__${arm#Qwen3-4B__}/head_sets_contrast.json"; [ -s "$f" ] && IN="$IN $f" || { echo "[$(date -Is)] missing in-domain own sets for $arm: not locking"; exit 2; }
  for f in "$A/DT-006/codiesp/transfer/$arm/HD-rank-b0/head_sets_contrast_trace.json" "$A/DT-007/B2/own_rank/$arm/HD-rank-b0/head_sets_contrast_trace.json"; do [ -s "$f" ] && { IN="$IN $f"; break; }; done
  for r in DT-001 DT-000; do c="$A/$r/runs/$arm/config.json"; [ -s "$c" ] && { IN="$IN $c"; break; }; done
done
f="$A/DT-006/codiesp/transfer/base-Qwen3-4B/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$f" ] && IN="$IN $f"
python scripts/dt007/lock.py write --out "$R/LOCK.json" --repo . --code $CODE --inputs $IN --rule "PLAN/DT-007-EXPLAIN.md §7 (pre-registered 2026-11-01 18:56 EST)"
echo "[$(date -Is)] DT007_LOCKE_DONE rc=$?"
