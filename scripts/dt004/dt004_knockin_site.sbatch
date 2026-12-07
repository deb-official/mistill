#!/bin/bash
#SBATCH --job-name=dt004ki
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 3, lock-brief L5 (2026-10-24): necessity + knock-in of a head SET measured at one event SITE (default: the final-line
# P2 ranking `head_sets_contrast_final.json`, final-line events and final-line donors), written to HD-MQ-<tag>-<site>/, which links
# the pass-1 files (attr.npz, events.jsonl, meta.json) of HD-MQ-<tag> -- the pooled results there are untouched, and linking every
# attributed note keeps knockin_bins' donor cycle identical to the pooled run. Also reads the POOLED set's existing pass-2 records at
# the same site (KNOCKIN_<site>.log in HD-MQ-<tag>), the like-for-like comparison. Development only.
#   sbatch -p rtx-devel -t 01:00:00 --export=ALL,DEV_TAG=dev2,SITE=final,N_RANK=60 scripts/dt004/dt004_knockin_site.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"
TAG="${DEV_TAG:-dev2}"; SITE="${SITE:-final}"; N_RANK="${N_RANK:-60}"; SRC="$A/HD-MQ-$TAG"; OUT="$A/HD-MQ-$TAG-$SITE"
SETS="${SETS:-$SRC/head_sets_contrast_$SITE.json}"; DATA="$D/data/musique/mq_$TAG/mq_train"; TR="$A/TR-011-$TAG"
[ -f "$SETS" ] || { echo "no head-set file $SETS"; exit 2; }
echo "[$(date -Is)] L5 site knock-in: tag $TAG site $SITE sets $SETS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
mkdir -p "$OUT"; n=0
for d in "$SRC"/*/; do
  e=$(basename "$d"); [ -f "$d/attr.npz" ] || continue; mkdir -p "$OUT/$e"; n=$((n + 1))
  for f in attr.npz events.jsonl meta.json; do [ -e "$d/$f" ] && ln -sfn "$d/$f" "$OUT/$e/$f"; done
done
echo "linked the pass-1 files of $n attributed notes"
python scripts/knockin_bins.py --task musique --model "$D/models/Qwen3-14B" --data "$DATA" --run-dir "$TR" --out "$OUT" --sets "$SETS" \
  --yarn-factor 1.0 --split train --limit "$N_RANK" --bins 8,40 --site "$SITE"
rc=$?
python scripts/read_knockin.py --run-dir "$OUT" 2>&1 | grep -v Warning > "$OUT/KNOCKIN.log"
python scripts/read_knockin.py --run-dir "$SRC" --site "$SITE" 2>&1 | grep -v Warning > "$SRC/KNOCKIN_$SITE.log"
echo "[$(date -Is)] rc $rc; $(ls "$OUT"/*/pass2.done 2>/dev/null | wc -l) notes with pass 2; DT004_KNOCKIN_SITE_DONE"
