#!/bin/bash
# DT-006 task-half reads on one CodiEsp batch, fixed before any output (PLAN/DT-006-CODIESP.md §6b item 4: TAG=test250; §6c item 3, the task
# half of the language axis: TAG=conf_en). Two steps, the plan's own: the teacher's native read (scripts/dt005/screen_native.py, teacher only,
# the gate's scoring and reference rule) -> NATIVE_<tag>.json; then the frozen transfer reader's TASK half on that batch (--gen-tag <tag>,
# --data the batch, no --mech) -> TRANSFER_RESULT_<tag>.{json,md}. Guards: the teacher's packed records and every arm's GEN-<tag> records
# cover the batch manifest; an existing output is never overwritten; the §6 TRANSFER_RESULT is never a target.
#   TAG=conf_en TEACHER_RUN=$A/DT-005/codiesp/TR-conf_en sbatch -p cpu --gres= -c 4 --mem=16G -t 00:30:00 --export=ALL -J dt006txr_en scripts/dt006/reads_task_batch.sh
#   TAG=test250 TEACHER_RUN=$A/DT-006/codiesp/transfer/teacher/GEN-test250 sbatch ... -J dt006txr_t250 scripts/dt006/reads_task_batch.sh
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; T="$A/DT-006/codiesp/transfer"; O="$A/DT-006/codiesp"
TAG="${TAG:?conf_en | test250}"; TR="${TEACHER_RUN:?the teacher packed run dir for the batch}"; BD="$D/data/codiesp/screen/$TAG"
[ "$TAG" = conf ] && { echo "conf is the §6 batch: refusing"; exit 4; }
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
N=$(grep -c . "$BD/manifest.jsonl" 2>/dev/null || echo 0); [ "$N" -gt 0 ] || { echo "no manifest at $BD"; exit 2; }
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B"; bad=0
nt=$(ls "$TR/examples/"*/record.json 2>/dev/null | wc -l); [ "$nt" -ge "$N" ] || { echo "teacher records $nt/$N in $TR"; bad=1; }
for a in $ARMS; do n=$(ls "$T/$a/GEN-$TAG/examples/"*/record.json 2>/dev/null | wc -l); [ "$n" -ge "$N" ] || { echo "short $a GEN-$TAG $n/$N"; bad=1; }; done
[ $bad -eq 0 ] || { echo "inputs incomplete: not reading"; exit 2; }
echo "[$(date -Is)] task-half reads on $TAG (n = $N) on $(hostname), commit $(git rev-parse --short HEAD); teacher + 16 arms complete"
NAT="$O/NATIVE_$TAG.json"; OUT="$O/TRANSFER_RESULT_$TAG"
if [ ! -s "$NAT" ]; then
  python scripts/dt005/screen_native.py --task codiesp --data "$BD" --teacher "$TR" --ret-val "$D/data/codiesp/stageA/retrieval_v1/ret_val_top500.jsonl" \
    --raw "$D/data/codiesp/raw" --out "$NAT" > "$O/NATIVE_$TAG.log" 2>&1; r=$?; echo "[$(date -Is)] native rc=$r"; [ $r -eq 0 ] && [ -s "$NAT" ] || exit 1
fi
[ -e "$OUT.json" ] && { echo "exists, not overwritten: $OUT.json"; exit 0; }
python scripts/dt006/codiesp_transfer_read.py --data "$BD" --root "$T" --native-conf "$NAT" --out "$OUT" --gen-tag "$TAG" > "$OUT.log" 2>&1; rc=$?
echo "[$(date -Is)] TRANSFER_RESULT_$TAG rc=$rc $( [ -s "$OUT.json" ] && sha256sum "$OUT.json" | cut -c1-16)"
echo "[$(date -Is)] DT006_TASK_READ_DONE tag=$TAG rc=$rc"; exit $rc
