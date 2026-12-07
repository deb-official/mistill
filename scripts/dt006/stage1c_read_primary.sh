#!/bin/bash
# DT-006 Stage 1c: the pre-registered own-heads reads of one passing candidate (stamp reviews/results/DT-006-8B-otherfamily.md, "The reading"
# (2)-(3); lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json, amendment 9 for the seed-1 line). Run it ON the candidate's cluster in a CPU job,
# after sourcing that cluster's site file (AICR: srun -p cpu; Explorer: srun -p short). Guards first: the readers' sha256 = the lock's, and
# every compared arm's chain complete (HD-S 100 / 100 ranked notes + head sets, knock-in 150 / 150 notes + readout). Then the reads with the
# pre-registered flags: the PRIMARY (s0 pair, P2C k = 40, note-clustered; detected iff the 95% interval lies above 0; the median delta beside),
# the k = 8 row and the levels (read_m4.py). SEEDS="0 1" adds the seed-1 replication line and the two-seed note-clustered row (descriptive).
#   source slurm/site-aicr.sh && CAND=Llama-3.1-8B-Instruct LSTAR=0.03 srun -p cpu -c 4 --mem=16G -t 00:30:00 bash scripts/dt006/stage1c_read_primary.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source the site file of the cluster first}"; A=$D/artifacts
: "${CAND:?set CAND}"; : "${LSTAR:?set LSTAR to the pick in the memo}"; SEEDS="${SEEDS:-0}"
cd $D/repo; source $D/envs/mistill/bin/activate
mech () { echo "${CAND}__mech_l${LSTAR}__s$1"; }; cot () { echo "${CAND}__vanilla_bf16__s$1"; }
echo "# DT-006 Stage 1c — $CAND own-heads read: pre-registered primary and descriptive rows ($(date -Iseconds), host $(hostname), job ${SLURM_JOB_ID:-none}, repo $(git rev-parse --short HEAD); λ* = $LSTAR; seeds $SEEDS)"
echo; echo "Reader hashes vs lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json:"
python - <<'PY'
import json, hashlib, sys
L = json.load(open("PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json"))["code_sha256"]
bad = 0
for f in ["scripts/m4_paired.py", "scripts/read_m4.py"]:
    now = hashlib.sha256(open(f, "rb").read()).hexdigest(); ok = now == L[f]; bad += not ok
    print(f"  {f}  now={now[:16]}  lock={L[f][:16]}  {'MATCH' if ok else 'MISMATCH'}")
sys.exit(1 if bad else 0)
PY
echo; echo "Guards (every compared arm):"
ARMS=""; for s in $SEEDS; do ARMS="$ARMS $(mech $s) $(cot $s)"; done
for x in $ARMS; do
  nh=$(ls $A/HD-S-$x/*/attr.npz 2>/dev/null | wc -l); hs=$(ls $A/HD-S-$x/head_sets_contrast.json 2>/dev/null | wc -l)
  np=$(ls $A/M6-$x/*/pass2.done 2>/dev/null | wc -l); fj=$(ls $A/M6-$x/faithfulness2.json 2>/dev/null | wc -l)
  echo "  $x: HD-S ranked notes $nh / 100, head sets $hs, knock-in notes $np / 150, readout $fj"
  [ "$nh" = 100 ] && [ "$hs" = 1 ] && [ "$np" = 150 ] && [ "$fj" = 1 ] || { echo "NOT COMPLETE: $x"; exit 3; }
done
run () { echo; echo "\`$*\`"; echo; "$@"; }
pairs () { local p=""; for s in "$@"; do p="$p,$(mech $s):$(cot $s)"; done; echo "${p#,}"; }
echo; echo "## PRIMARY — MISTILL(λ* = $LSTAR) s0 − CoT-KD s0, own-heads P2C knock-in recovery k=40, note-clustered (detected iff the 95% interval lies above 0)"
run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs 0)
echo; echo "## descriptive: the primary pair at k=8"
run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 8 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs 0)
if [ "$SEEDS" != 0 ]; then
  for s in $SEEDS; do [ "$s" = 0 ] && continue
    echo; echo "## descriptive: the seed-$s replication line (k=40, then k=8)"
    run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs $s)
    run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 8 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs $s)
  done
  echo; echo "## descriptive: all seed pairs, note-clustered (k=40, then k=8)"
  run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs $SEEDS)
  run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 8 --min-range 1.0 --cluster-notes --markdown --pairs $(pairs $SEEDS)
fi
echo; echo "## descriptive: levels (read_m4.py; medians over the 150 test notes, own global top-k; teacher HD-002 on 100 val notes)"
ORD=""; for s in $SEEDS; do ORD="$ORD,$(mech $s),$(cot $s)"; done
run python scripts/read_m4.py --artifacts $A --prefix M6- --teacher $A/HD-002 --order ${ORD#,},${CAND}__base,SmolLM3-3B__base --only --markdown
echo; echo "[$(date -Iseconds)] S1C_READ_DONE $CAND"
