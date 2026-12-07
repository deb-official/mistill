#!/bin/bash
# lambda_ef_gen_box.sh -- ON THE LAPTOP (nohup): rent ONE 1x H100 80 GB box, set it up (scripts/dt002/lambda_setup.sh), stage the
# inputs of the DT-003 A1 pilot's BEHAVIOURAL half from AICR (teacher + the two bf16 s0 students, the four condition sets, cases.jsonl
# -- never the approval sheet), run box_ef_gen.sh (vLLM, three arms in sequence), pull the generations back to AICR's canonical
# gen/<arm>/ dirs (pull_ef_gen_box.sh, containment-verified), terminate, then run ef_read.sh on AICR with the frozen ledger and
# append its output to this log. Failure before the run terminates the box at once; after it keeps the box and says so. State
# file makes it resumable. Log ~/lambda_launcher/ef_gen_box.log.
# NEVER edit this file while an instance runs (bash reads by byte offset): copy, edit, kill, restart (state file resumes).
#   TAG=pilot_dev30_au2 PREFIX=ef_pilot30a2 N=4 nohup bash scripts/rebuttal/plan3/lambda_ef_gen_box.sh >/dev/null 2>&1 &
set -uo pipefail
TYPES="${TYPES:-gpu_1x_h100_pcie,gpu_1x_h100_sxm5}"; TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"; N="${N:-4}"
export PATH=$HOME/.local/bin:$PATH
ARMS="${ARMS:-teacher Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0}"
BOXNAME="${BOXNAME:-dt003-ef-gen}"
LOG=~/lambda_launcher/ef_gen_box_${TAG}${SUFFIX:-}.log; ST=~/lambda_launcher/ef_gen_box_${TAG}${SUFFIX:-}.state; touch "$ST"   # SUFFIX: one orchestrator per box
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 aicr-jump"; REPO=~/research/code/mistill; KEY=~/.ssh/lambda-gpu
AREPO=${AICR_DURABLE}/repo
WPATHS=""; for a in $ARMS; do case "$a" in teacher) WPATHS="$WPATHS models/Qwen3-14B";; base-Qwen3-4B) WPATHS="$WPATHS models/Qwen3-4B";; base-Qwen3-*) :;; Qwen3-4B__vanilla__s*) WPATHS="$WPATHS artifacts/DT-000/runs/$a/final";; *) WPATHS="$WPATHS artifacts/DT-001/runs/$a/final";; esac; done   # base-Qwen3-<other>: downloaded on the box (box_ef_gen.sh)
STAGE_PATHS="${WPATHS# } data/mimic4/${PREFIX}_original data/mimic4/${PREFIX}_flipped data/mimic4/${PREFIX}_irrelevant data/mimic4/${PREFIX}_order artifacts/REBUTTAL/A1/$TAG/cases.jsonl"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "orchestrator start pid $$ for the behavioural half (tag $TAG, prefix $PREFIX, n $N; types $TYPES)"
if ! grep -q "^ip " "$ST"; then
  while :; do
    for T in $(echo "$TYPES" | tr ',' ' '); do
      out=$(lambda-cloud launch --type "$T" --name "$BOXNAME" --keys lambda-gpu-key --wait 900 2>&1)
      if echo "$out" | grep -q '^ready:'; then
        id=$(echo "$out" | sed -n 's/^ready: \([0-9a-f]*\).*/\1/p'); ip=$(echo "$out" | sed -n 's/.*ubuntu@\([0-9.]*\).*/\1/p')
        printf 'id %s\nip %s\ntype %s\n' "$id" "$ip" "$T" >> "$ST"; log "LAUNCHED $id $ip $T"; break 2
      fi
      if echo "$out" | grep -q '^launched:'; then
        id=$(echo "$out" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p'); log "launched $id but not ready within 900 s; terminating it"
        [ -n "$id" ] && lambda-cloud term "$id" >> "$LOG" 2>&1
      fi
    done
    sleep 90
  done
fi
ID=$(awk '$1=="id"{print $2}' "$ST" | tail -1); IP=$(awk '$1=="ip"{print $2}' "$ST" | tail -1); BOX="ubuntu@$IP"
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
die_term() { log "FAILED before the run: $*; saving the box logs and terminating $ID"; $SSHB "$BOX" 'tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/ef_gen_box_${TAG}.boxlogs.tgz 2>/dev/null; lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID"; exit 1; }
for i in $(seq 1 30); do $SSHB "$BOX" true 2>/dev/null && break; sleep 20; done
$SSHB "$BOX" true 2>/dev/null || die_term "ssh never came up"
log "box up: $($SSHB "$BOX" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1; lscpu | grep "Model name" | head -1' 2>/dev/null | tr '\n' ' ')"
if ! grep -q "^setup" "$ST"; then
  (cd "$REPO" && git archive --format=tar HEAD) | $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -x -C ~/mistill/repo' || die_term "repo archive push"
  $SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt002/lambda_setup.sh' >/dev/null 2>&1 || true
  $SSHB "$BOX" 'grep -q SETUP_DONE ~/mistill/logs/setup.log' || die_term "setup did not finish (setup.log saved)"
  echo "setup $(date +%s)" >> "$ST"; log "setup done: $($SSHB "$BOX" 'grep -E "1-core loop|opd env|ninja:" ~/mistill/logs/setup.log | tail -3' 2>/dev/null | tr '\n' ' | ')"
fi
if ! grep -q "^staged" "$ST"; then
  for try in 1 2 3; do
    out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/dt002/stage_box.sh $BOX $STAGE_PATHS 2>&1 | tail -12")
    log "stage (try $try): $(echo "$out" | tr '\n' ' | ')"; echo "$out" | grep -q STAGE_OK && break; sleep 60
  done
  echo "$out" | grep -q STAGE_OK || die_term "staging incomplete after 3 tries"
  echo "staged $(date +%s)" >> "$ST"
fi
if ! grep -q "^started" "$ST"; then
  $SSHB "$BOX" "cd ~/mistill/repo && (TAG=$TAG PREFIX=$PREFIX N=$N ARMS=\"$ARMS\" setsid nohup bash scripts/rebuttal/plan3/box_ef_gen.sh > ~/mistill/logs/ef_gen.box.log 2>&1 &)" || die_term "could not start the runner"
  echo "started $(date +%s)" >> "$ST"; log "runner started on the box"
fi
while :; do
  st=$($SSHB "$BOX" "ls ~/mistill/logs 2>/dev/null | grep -E '^ef_gen.*\.(done|failed)$' | tr '\n' ' '; for a in $ARMS; do f=~/mistill/artifacts/REBUTTAL/A1/$TAG/gen/\$a/gen_meta.jsonl; [ -f \$f ] && echo -n \"\$a:\$(wc -l < \$f) \"; done; tail -1 ~/mistill/logs/ef_gen_teacher.log 2>/dev/null | cut -c1-120" 2>/dev/null | tr '\n' ' ')
  log "box: ${st:-no state yet}"
  if echo "$st" | grep -q "ef_gen.failed"; then log "runner FAILED on the box (see ~/mistill/logs on $BOX); box $ID KEPT for inspection -- terminate by hand after pulling logs"; exit 1; fi
  echo "$st" | grep -q "ef_gen.done" && break
  sleep 300
done
out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/rebuttal/plan3/pull_ef_gen_box.sh $BOX $TAG $ARMS 2>&1 | tail -8"); log "pull: $(echo "$out" | tr '\n' ' | ')"
echo "$out" | grep -q PULL_OK || { log "pull incomplete; box $ID KEPT for a manual pull"; exit 1; }
lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID after the verified pull"
log "=== ef_read $TAG (behavioural half, accepted cases only)"
$AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts && srun -p cpu -t 20 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX \$A/REBUTTAL/A1/$TAG/approval_ledger.csv 2>&1 | grep -v '^srun:' | tail -70 | cut -c1-240" >> "$LOG" 2>&1
log "DONE behavioural half"
