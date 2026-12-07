#!/bin/bash
# DT-005 gates hand-off waiter (ON THE LAPTOP, nohup; record §6.5, the author's gates 2026-10-28). Each stage proceeds only if the previous
# gate passed; any failure stops the chain (logged), nothing is retried blindly:
#   A  gate 1 jobs (G1="ids") all COMPLETED -> on Explorer: char_lock.py (the §1.5 verdicts; exits 1 unless both CALIBRATED), the paired
#      dev read-backs, r1_gap.py -> if the lock was written: submit gate 2 (EURLEX, programming) and pilot_prep.sbatch
#   B  the reliability job (REL=id) COMPLETED -> both RESUME_CHECK verdicts PASS -> segment lengths from the measured s/step and memory
#      growth on that device (85% of its memory, at most 120 steps per segment)
#   C  pilot_prep COMPLETED -> pilot_lock.py (refuses unless B passed) -> submit the six pilot_chain.sbatch runs (vanilla / mech /
#      randheads x seeds 0 / 1) on the same partition and GPU type
# Log: ~/lambda_launcher/dt005_gates_waiter.log. Usage: G1="11432521 11432522 11432523" REL=11433078 nohup bash gates_waiter.sh &
# Resume after stage A: FROM=B REL=<reliability job> PP=<pilot prep job> nohup bash gates_waiter.sh & (2026-10-28 05:28 the first run stopped
# in stage B on its inline segment heredoc although both verdicts were PASS; stage B now calls seg_lengths.py, retries, logs the raw
# output; stage C checks every sbatch id and retries QOS refusals. The chains: s0 x 3 and CoT-KD s1 on multigpu, MISTILL s1 and
# random-head s1 on `gpu` (8 h; its own per-user QOS), all on H200, so the six can run at once under the two 4-job caps.)
set -uo pipefail
LOG=~/lambda_launcher/dt005_gates_waiter.log; M=${EXPLORER_DURABLE}; PART="-p multigpu --gres=gpu:h200:1"
X="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 explorer"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
ex() { $X "cd $M/repo && source slurm/site-explorer.sh >/dev/null && source $M/envs/mistill/bin/activate && $*" 2>&1 | grep -v "WARNING\|post-quantum\|store now\|upgraded"; }
states() { $X "sacct -j $(echo $1 | tr ' ' ',') -X -n -o State 2>/dev/null; echo SQ_OK" 2>/dev/null; }
wait_done() {   # wait_done "<ids>" <label>: 0 when all COMPLETED, 1 when any ended otherwise
  while :; do
    s=$(states "$1"); echo "$s" | grep -q SQ_OK || { sleep 120; continue; }
    s=$(echo "$s" | grep -v "SQ_OK\|WARNING" | awk '{print $1}')
    n=$(echo "$1" | wc -w); done_n=$(echo "$s" | grep -c "^COMPLETED"); bad=$(echo "$s" | grep -cE "FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL")
    [ "$bad" -gt 0 ] && { log "$2: a job ended badly: $(echo $s | tr '\n' ' ')"; return 1; }
    [ "$done_n" -ge "$n" ] && { log "$2: all COMPLETED"; return 0; }
    sleep 120
  done
}
FROM="${FROM:-A}"; REL="${REL:?}"
log "waiter start (from stage $FROM): gate 1 = ${G1:-done}; reliability = $REL; pilot prep = ${PP:-from stage A}"
if [ "$FROM" = A ]; then
# ---- A
G1="${G1:?}"
wait_done "$G1" "gate 1" || { log "STOP: gate 1 did not complete"; exit 1; }
out=$(ex "python scripts/dt005/char_lock.py --artifacts $M/artifacts/DT-005 --data $M/data --out $M/artifacts/DT-005/CHAR_LOCK.json; echo RC=\$?"); log "char_lock: $(echo "$out" | tr '\n' ' ')"
ex "python scripts/dt005/readback_paired.py $M/artifacts/DT-005/eurlex_to_r1/READBACK_b1 $M/artifacts/DT-005/eurlex_to_r1/READBACK_b1_PAIRED; python scripts/dt005/readback_paired.py $M/artifacts/DT-005/bigcodebench_tci_r1/READBACK_b1 $M/artifacts/DT-005/bigcodebench_tci_r1/READBACK_b1_PAIRED; python scripts/dt005/r1_gap.py --teacher $M/artifacts/DT-005/bigcodebench_tci_r1 --student $M/artifacts/DT-005/pilot/eval/base --out $M/artifacts/DT-005/pilot/R1_GAP" >> "$LOG"
echo "$out" | grep -q "RC=0" || { log "STOP: gate 1 not passed (no CHAR_LOCK.json) -- pause and diagnose"; exit 1; }
G2=$(ex "sbatch --parsable $PART -J dt005g2_eur --export=ALL,TASK=eurlex scripts/dt005/gate2_confirm.sbatch; sbatch --parsable $PART -J dt005g2_bcb --export=ALL,TASK=bigcodebench scripts/dt005/gate2_confirm.sbatch" | tr '\n' ' ')
PP=$(ex "sbatch --parsable $PART -J dt005_pprep --export=ALL scripts/dt005/pilot_prep.sbatch" | tail -1)
log "submitted gate 2: $G2; pilot prep: $PP"
else PP="${PP:?}"; fi
# ---- B
wait_done "$REL" "reliability" || { log "STOP: the reliability job did not complete"; exit 1; }
for try in 1 2 3; do
  raw=$(ex "python scripts/dt005/seg_lengths.py --reliability \$(ls -d $M/artifacts/DT-005/pilot/reliability/*/ | tail -1); echo RC=\$?")
  seg=$(echo "$raw" | grep "^SEGJSON " | sed 's/^SEGJSON //'); [ -n "$seg" ] && break
  log "reliability: try $try gave no segment lengths; raw: $(echo "$raw" | tr '\n' ' ' | cut -c1-800)"; sleep 60
done
log "reliability: $seg ($(echo "$raw" | grep -o 'RC=[0-9]*'))"
echo "$raw" | grep -q "RC=0" || { log "STOP: the exact-resume test did not pass on this device (or no segment lengths) -- pause and diagnose"; exit 1; }
SM=$(echo "$seg" | python3 -c "import json,sys; print(json.load(sys.stdin)['mech']['SEG'])"); SR=$(echo "$seg" | python3 -c "import json,sys; print(json.load(sys.stdin)['randheads']['SEG'])")
# ---- C
wait_done "$PP" "pilot prep" || { log "STOP: pilot prep did not complete"; exit 1; }
DEV=$(echo "$seg" | python3 -c "import json,sys; print(json.load(sys.stdin)['device'])")
out=$(ex "python scripts/dt005/pilot_lock.py --artifacts $M/artifacts --data $M/data --reliability $M/artifacts/DT-005/pilot/reliability/$DEV > /dev/null; echo RC=\$?"); log "pilot_lock: $(echo "$out" | tr '\n' ' ')"
echo "$out" | grep -q "RC=0" || { log "STOP: no pilot lock -- pause and diagnose"; exit 1; }
sub() {   # sub <job name> <partition args> <exports>: sbatch until a numeric id comes back (refusals retried every 5 min, 12 tries)
  local t id; for t in $(seq 1 12); do
    id=$(ex "sbatch --parsable $2 -J $1 --export=ALL,$3 scripts/dt005/pilot_chain.sbatch" | tail -1)
    [[ "$id" =~ ^[0-9]+$ ]] && { echo "$id"; return 0; }
    log "sbatch $1 refused ($id); retry in 300 s"; sleep 300
  done; return 1
}
C=""
for s in 0 1; do for spec in "vanilla:80000" "mech:$SM" "randheads:$SR"; do arm=${spec%%:*}; sg=${spec##*:}
  part="$PART"; [ "$s" = 1 ] && [ "$arm" != vanilla ] && part="-p gpu --gres=gpu:h200:1 --time=08:00:00"
  id=$(sub "dt005pc_${arm}_s$s" "$part" "ARM=$arm,SEED=$s,SET=train2k,SEG=$sg") || { log "STOP: could not submit dt005pc_${arm}_s$s"; exit 1; }
  C="$C $id"; done; done
log "submitted the six pilot chains:$C (SEG mech $SM s, randheads $SR s)"
echo "$C" > ~/lambda_launcher/dt005_pilot_chains.txt
log "waiter done (stages A-C); evaluation is submitted per run when its chain completes"
