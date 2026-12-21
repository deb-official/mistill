#!/bin/bash
# DT-014 (PLAN/DT-014-R2-RUNS.md §7): stage one Lambda box's inputs from the track's AICR tree. Run INSIDE an AICR cpu job
# (never the login node):
#   srun -p cpu -c 4 --mem 8G -t 04:00:00 bash scripts/dt014/stage_box.sh Q|S <box ip>
# 1. writes DT-014/inputs_<box>.sha256 on AICR: a sha256 line per file of every staged path (box-relative, links followed);
# 2. rsyncs each path (links followed, no checkpoint.pt) to the box's tree /home/ubuntu/mistill, three tries each;
# 3. copies the list to the box and runs `sha256sum -c` there: STAGE_OK only if every file matches.
# The box's code (repo/) is shipped separately as a git archive of the locked commit.
set -uo pipefail
BOX="${1:?Q or S}"; H="${2:?box ip}"
T=/scratch/saharoy_d_neu/dt014/tree; BR=/home/ubuntu/mistill
KEY=$HOME/.ssh/id_ed25519_lambda; E="ssh -i $KEY -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ServerAliveInterval=30"
COMMON="artifacts/DT-001/targets_mech_dtk artifacts/DT-000/targets_dtk artifacts/DT-000/las_sim artifacts/TR-007 artifacts/TR-008
 data/mimic4/dtk data/mimic4/tr006k data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv data/icd10cm"
case "$BOX" in
  Q) P="$COMMON models/Qwen3-4B artifacts/HD-S-Qwen3-4B" ;;
  S) P="$COMMON models/SmolLM3-3B artifacts/HD-S-SmolLM3-3B data/mimic4/tr006k_V1 data/mimic4/tr006k_V2
        artifacts/DT-000/runs/SmolLM3-3B__vanilla__s0 artifacts/HD-S-SmolLM3-3B__vanilla__s0"
     for l in 0.001 0.003 0.01 0.03 0.1; do
       r=SmolLM3-3B__mech_fp32_l${l}__s0; P="$P artifacts/DT-001/runs/$r artifacts/DT-001/eval/${r}_val"
       [ -e "$T/artifacts/HD-S-$r" ] && P="$P artifacts/HD-S-$r"
     done ;;
  *) echo "box Q or S"; exit 2 ;;
esac
cd "$T"
mkdir -p artifacts/DT-014; LIST="artifacts/DT-014/inputs_$BOX.sha256"
[ -s "$LIST" ] || { find -L $P -type f ! -name 'checkpoint.pt*' -print0 | sort -z | xargs -0 sha256sum > "$LIST.tmp" && mv "$LIST.tmp" "$LIST"; }
echo "[$(date -u +%T)] list $LIST: $(wc -l < "$LIST") files, $(cut -c67- "$LIST" | tr '\n' '\0' | du -cLh --files0-from=- | tail -1 | cut -f1)"
# the tokenizer of the teacher (train_student's --teacher path exists; no weights are read for these arms)
P="$P models/Qwen3-14B"
for p in $P; do
  ok=""
  for i in 1 2 3; do
    if [ "$p" = models/Qwen3-14B ]; then
      rsync -aRL --partial --timeout=600 -e "$E" --exclude '*.safetensors' --exclude '*.bin' "$p" "ubuntu@$H:$BR/" && { ok=1; break; }
    else
      rsync -aRL --partial --timeout=600 -e "$E" --exclude 'checkpoint.pt*' "$p" "ubuntu@$H:$BR/" && { ok=1; break; }
    fi
    echo "  $p attempt $i failed"
  done
  [ -n "$ok" ] && echo "[$(date -u +%T)] OK $p" || { echo "[$(date -u +%T)] STAGE_FAILED $p"; exit 1; }
done
rsync -aR -e "$E" "$LIST" "ubuntu@$H:$BR/" || { echo STAGE_FAILED list; exit 1; }
if $E "ubuntu@$H" "cd $BR && sha256sum --quiet -c $LIST"; then echo "[$(date -u +%T)] STAGE_OK box $BOX $H ($(wc -l < "$LIST") files verified by sha256 on the box)"
else echo "[$(date -u +%T)] STAGE_FAILED verify"; exit 1; fi
