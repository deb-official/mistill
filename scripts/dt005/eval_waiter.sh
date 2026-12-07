#!/bin/bash
# DT-005 pilot evaluation waiter (ON THE LAPTOP, nohup; record §6.5), beside gates_waiter.sh: once a pilot chain has left the queue with its
# final/ written, submits that run's pilot_eval.sbatch on Explorer's `gpu` partition (its own QOS: the chains' multigpu slots stay free), one
# H200, 3 h (the first evaluation took 50 min; 8 h until 2026-10-28 13:25, which backfilled late; every stage skips on content, so a
# rerun resumes); a chain that ends without final/ is logged and that run is not evaluated (the others continue). An ended evaluation is checked
# by its OUTPUTS (playbook rule 37: exit 0 is not a result): both knock-in summaries, M1, and the native generations on b0 / b1 / b2 at
# the manifests' counts. It reads no outcome -- the comparison (pilot_compare.py) runs only once all six runs are evaluated and every task is
# sandbox-scored. A queue read counts only when squeue itself exited 0, and a job counts as GONE only after two consecutive such reads without
# it (2026-10-28 15:07: a failed read whose OK marker still printed closed all five live jobs as gone; nothing was submitted or cancelled).
#   nohup bash scripts/dt005/eval_waiter.sh > /dev/null 2>&1 &        log: ~/lambda_launcher/dt005_eval_waiter.log
set -uo pipefail
LOG=~/lambda_launcher/dt005_eval_waiter.log; ST=~/lambda_launcher/dt005_eval_state; mkdir -p "$ST"
M=${EXPLORER_DURABLE}; P=$M/artifacts/DT-005/pilot; BS=$M/data/bigcodebench/screen
X="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 explorer"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
ex() { $X "cd $M/repo && source slurm/site-explorer.sh >/dev/null && { $*; }" 2>&1 | grep -v "WARNING\|post-quantum\|store now\|upgraded"; }
run_of() { case "$1" in vanilla) echo "Qwen3-4B__vanilla_bcb__s$2" ;; mech) echo "Qwen3-4B__mech_bcb_l0.01__s$2" ;;
  randheads) echo "Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s$2" ;; esac; }
# true only on the second consecutive good queue read without job name $1 ($2 marks the first such read; seeing the name clears it)
gone() { if echo "$q" | grep -qx "$1"; then rm -f "$2"; return 1; fi; [ -f "$2" ] && return 0; touch "$2"; return 1; }
log "eval waiter start"
while :; do
  q=$(ex "n=\$(squeue -u \$USER -h -o %j) && { echo \"\$n\"; echo SQ_OK; }")
  echo "$q" | grep -qx SQ_OK || { log "queue read failed (not counted): $(echo "$q" | head -1 | cut -c1-200)"; sleep 120; continue; }
  open=0
  for spec in vanilla:0 mech:0 randheads:0 vanilla:1 mech:1 randheads:1; do
    arm=${spec%%:*}; s=${spec##*:}; run=$(run_of $arm $s); f="$ST/$run"
    [ -f "$f.done" ] && continue
    open=1
    if [ -f "$f.job" ]; then
      gone "dt005pe_${arm}_s$s" "$f.eabsent" || continue
      chk=$(ex "o=$P/eval/$run; for x in CAUSAL-b1_P2C.json CAUSAL-b1_P2.json M1-b1/mechanism.json; do [ -s \$o/\$x ] || echo MISSING_\$x; done
        for b in b0 b1 b2; do n=\$(ls \$o/GEN-\$b/generations/ 2>/dev/null | grep -c '\.txt\$'); N=\$(wc -l < $BS/\$b/manifest.jsonl); [ \$n -ge \$N ] || echo SHORT_GEN-\${b}_\${n}/\${N}; done; echo CHECKED")
      echo "$chk" | grep -q CHECKED || continue
      if echo "$chk" | grep -q "MISSING\|SHORT"; then log "eval $run (job $(cat "$f.job")) ended with gaps: $(echo "$chk" | grep "MISSING\|SHORT" | tr '\n' ' ')"; touch "$f.gaps"
      else log "eval $run (job $(cat "$f.job")) complete: outputs present"; fi
      touch "$f.done"; rm -f "$f.eabsent"; continue
    fi
    gone "dt005pc_${arm}_s$s" "$f.cabsent" || continue
    fin=$(ex "[ -s $P/runs/$run/final/config.json ] && echo FINAL_OK; echo CHECKED")
    echo "$fin" | grep -q CHECKED || continue
    if echo "$fin" | grep -q FINAL_OK; then
      id=$(ex "sbatch --parsable -p gpu --gres=gpu:h200:1 --time=03:00:00 -J dt005pe_${arm}_s$s --export=ALL,RUN=$run scripts/dt005/pilot_eval.sbatch" | tail -1)
      if [[ "$id" =~ ^[0-9]+$ ]]; then echo "$id" > "$f.job"; rm -f "$f.cabsent"; log "submitted eval $run: $id"; else log "eval $run: sbatch refused ($id); retrying next round"; fi
    elif [ -s ~/lambda_launcher/dt005_pilot_chains.txt ]; then
      log "chain for $run left the queue without final/ -- not evaluated; diagnose"; touch "$f.done" "$f.nofinal"; rm -f "$f.cabsent"
    fi
  done
  [ $open -eq 0 ] && break
  sleep 300
done
log "eval waiter done: $(ls "$ST" | grep -c '\.done$') runs closed, $(ls "$ST" | grep -c '\.gaps$') with gaps, $(ls "$ST" | grep -c '\.nofinal$') without final/; no outcome read (the comparison runs only via pilot_compare.py, once all six are evaluated and fully scored)"
