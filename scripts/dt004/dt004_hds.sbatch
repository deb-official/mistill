#!/bin/bash
#SBATCH --job-name=dt004hds
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 7 (memo B2 §1b §8 step 1, §10): a trained student's OWN head ranking and recovery cell — the Stage-5 `dt004_rank.sbatch`
# recipe on the checkpoint: attribution on all 102 `mq_rank` questions, teacher-forced on the teacher's TR-011-rank traces (the HD-S
# convention) -> the final-site contrast (`ranking_contrast[P2]`, its top-40 = the student's own set for the recovery estimand and, at seed 0,
# for the causal route) -> necessity + knock-in of that set at final-line events and donors (k = 8, 40). Output HD-S-<RUN>/ (what
# `m4_paired.py --prefix HD-S- --kind P2 --k 40 --cfg global --min-range 1.0 --cluster-notes --group-map` reads). Refuses unless the scripts
# match ARTIFACTS.lock.json. Resumable (attribution skips when all 102 attr.npz exist).
#   sbatch -p rtx-batch -J dt004hds_<run> --export=ALL,RUN=Qwen3-4B__mech_mq_l0.01__s0 scripts/dt004/dt004_hds.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"
RUN="${RUN:?run name under DT-004/runs}"; MODEL="$A/DT-004/runs/$RUN/final"; HD="$A/HD-S-$RUN"; DATA="$D/data/musique/mq_rank"; TR="$A/TR-011-rank"; N=102
[ -f "$MODEL/config.json" ] || { echo "no checkpoint at $MODEL"; exit 2; }
python - "$A" <<'PY' || { echo "ARTIFACTS.lock check failed; not running"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
L = json.loads((Path(sys.argv[1]) / "DT-004/ARTIFACTS.lock.json").read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/attribute_heads.py", "scripts/read_attribution.py", "scripts/knockin_bins.py", "scripts/read_knockin.py", "src/mistill/tasks/musique.py", "src/mistill/mech.py") if sha(f) != L["code_sha256"][f]]
print("ARTIFACTS.lock check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
echo "[$(date -Is)] HD-S for $RUN on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD) -> $HD"
[ -n "${DRY:-}" ] && { echo "DRY: attribution + contrast + knock-in on $MODEL -> $HD"; exit 0; }
if [ "$(ls "$HD/"*/attr.npz 2>/dev/null | wc -l)" -lt "$N" ]; then
  python scripts/attribute_heads.py --task musique --model "$MODEL" --data "$DATA" --run-dir "$TR" --out "$HD" --mode full --yarn-factor 1.0 --split train --limit "$N"; echo "attribution rc $?"
fi
python scripts/read_attribution.py --contrast --run-dir "$HD" --site final --out "$HD/head_sets_contrast_final.json" > "$HD/CONTRAST_final.log" 2>&1; echo "contrast rc $?"
grep -n "calibration\|BH at" "$HD/CONTRAST_final.log" | head -4
python scripts/knockin_bins.py --task musique --model "$MODEL" --data "$DATA" --run-dir "$TR" --out "$HD" --sets "$HD/head_sets_contrast_final.json" \
  --yarn-factor 1.0 --split train --limit "$N" --bins 8,40 --site final; echo "knockin rc $?"
python scripts/read_knockin.py --run-dir "$HD" --site final 2>&1 | grep -v Warning > "$HD/KNOCKIN_final.log"
echo "[$(date -Is)] $(ls "$HD/"*/attr.npz 2>/dev/null | wc -l) attributed, $(ls "$HD/"*/pass2.done 2>/dev/null | wc -l) with pass 2; DT004_HDS_DONE"
