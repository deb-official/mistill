#!/bin/bash
# lambda_smoke_box.sh -- ON THE LAPTOP (nohup): rent ONE 1x H100 (SXM5 / PCIe; loop until stock -- it rotates by the minute),
# set it up (scripts/dt002/lambda_setup.sh: envs mistill + opd, Qwen3-4B from HF), stage the smoke's inputs from AICR
# (scripts/dt002/stage_box.sh: the teacher weights, the frozen MuSiQue split, one clinical development condition set + its
# case list / ledger, HD-002's ranking), run the DT-004 Stage-2 teacher smoke (scripts/dt004/dt004_smoke.sbatch as a plain
# script), pull artifacts/DT-004/smoke10 back to AICR (scripts/dt002/pull_box.sh, containment-verified) and terminate.
# A failure before the smoke starts terminates the box at once (the idle-burn lesson); a failure after it keeps the box for a
# manual pull and says so. State file -> resumable. Log ~/lambda_launcher/dt004_smoke.log. The GPU routing rule: this runs
# only when neither cluster starts the smoke within the 30-45 min window (PLAN §4; memory gpu-routing-rule).
# NEVER edit this file while an instance runs (bash reads by byte offset): copy, edit, kill, restart (the state file resumes).
#   nohup bash scripts/dt004/lambda_smoke_box.sh >/dev/null 2>&1 &
set -uo pipefail
TYPES="${TYPES:-gpu_1x_h100_sxm5,gpu_1x_h100_pcie}"; N_SMOKE="${N_SMOKE:-10}"
export PATH=$HOME/.local/bin:$PATH LAMBDA_MAX_PRICE="${LAMBDA_MAX_PRICE:-4.5}"
mkdir -p ~/lambda_launcher; LOG=~/lambda_launcher/dt004_smoke.log; ST=~/lambda_launcher/dt004_smoke.state; touch "$ST"
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 aicr-jump"; REPO=~/research/code/mistill; KEY=~/.ssh/lambda-gpu
AREPO=${AICR_DURABLE}/repo; AD=${AICR_DURABLE}
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "orchestrator start pid $$ (types $TYPES; max \$$LAMBDA_MAX_PRICE/h; N $N_SMOKE)"
if ! grep -q "^ip " "$ST"; then
  while :; do
    # the cluster may have started the smoke meanwhile: stop renting if its throughput table exists
    if $AICR "test -f $AD/artifacts/DT-004/smoke10/THROUGHPUT.md" 2>/dev/null; then log "the cluster smoke finished first; not renting"; exit 0; fi
    for T in $(echo "$TYPES" | tr ',' ' '); do
      out=$(lambda-cloud launch --type "$T" --name "dt004-smoke" --keys lambda-gpu-key --wait 900 2>&1)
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
die_term() { log "FAILED before the smoke: $*; saving the box logs and terminating $ID"; $SSHB "$BOX" 'tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/dt004_smoke.boxlogs.tgz 2>/dev/null; lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID"; exit 1; }
for i in $(seq 1 30); do $SSHB "$BOX" true 2>/dev/null && break; sleep 20; done
$SSHB "$BOX" true 2>/dev/null || die_term "ssh never came up"
log "box up: $($SSHB "$BOX" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1; lscpu | grep "Model name" | head -1' 2>/dev/null | tr '\n' ' ')"
if ! grep -q "^setup" "$ST"; then
  (cd "$REPO" && git archive --format=tar HEAD) | $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -x -C ~/mistill/repo' || die_term "repo archive push"
  $SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt002/lambda_setup.sh' >/dev/null 2>&1 || true
  $SSHB "$BOX" 'grep -q SETUP_DONE ~/mistill/logs/setup.log' || die_term "setup did not finish (setup.log saved)"
  echo "setup $(date +%s)" >> "$ST"; log "setup done: $($SSHB "$BOX" 'grep -E "1-core loop|ninja:|env torch|opd env" ~/mistill/logs/setup.log | tail -4' 2>/dev/null | tr '\n' ' | ')"
fi
if ! grep -q "^staged" "$ST"; then
  for try in 1 2 3; do
    out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/dt002/stage_box.sh $BOX models/Qwen3-14B data/musique/split_v1 data/mimic4/ef_pilot30a2_original artifacts/REBUTTAL/A1/pilot_dev30_au2/cases.jsonl artifacts/REBUTTAL/A1/pilot_dev30_au2/approval_ledger.csv artifacts/HD-002/head_sets_contrast.json 2>&1 | tail -10")
    log "stage (try $try): $(echo "$out" | tr '\n' ' | ')"; echo "$out" | grep -q STAGE_OK && break; sleep 60
  done
  echo "$out" | grep -q STAGE_OK || die_term "staging incomplete"
  echo "staged $(date +%s)" >> "$ST"
fi
if ! grep -q "^started" "$ST"; then
  $SSHB "$BOX" "cd ~/mistill/repo && mkdir -p ~/mistill/logs && MISTILL_DURABLE=\$HOME/mistill MISTILL_ROOT=\$HOME/mistill SLURM_JOB_ID=box N_SMOKE=$N_SMOKE nohup bash scripts/dt004/dt004_smoke.sbatch > ~/mistill/logs/dt004_smoke.log 2>&1 &" || die_term "could not start the smoke"
  echo "started $(date +%s)" >> "$ST"; log "smoke started on the box"
fi
# poll until DT004_SMOKE_DONE or a dead process; snapshot the log every 10 min
t0=$(date +%s)
while :; do
  sleep 300
  tail -3 <($SSHB "$BOX" 'tail -3 ~/mistill/logs/dt004_smoke.log' 2>/dev/null) | while read -r l; do log "  box: $l"; done
  if $SSHB "$BOX" 'grep -q DT004_SMOKE_DONE ~/mistill/logs/dt004_smoke.log' 2>/dev/null; then log "smoke finished on the box"; break; fi
  if ! $SSHB "$BOX" 'pgrep -f dt004_smoke.sbatch >/dev/null' 2>/dev/null; then log "the smoke process is gone without DT004_SMOKE_DONE; keeping the box for a manual pull ($BOX)"; exit 1; fi
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { log "4 h without completion; keeping the box for a manual look ($BOX)"; exit 1; }
done
out=$($AICR "cd $AREPO && bash scripts/dt002/pull_box.sh $BOX dt004_smoke artifacts/DT-004/smoke10 data/musique/_smoke 2>&1 | tail -8")
log "pull: $(echo "$out" | tr '\n' ' | ')"
if echo "$out" | grep -q PULL_OK; then
  $AICR "mkdir -p $AD/artifacts/DT-004 && rsync -a $AD/artifacts/DT-002/_box/dt004_smoke/artifacts/DT-004/smoke10/ $AD/artifacts/DT-004/smoke10/ && ls $AD/artifacts/DT-004/smoke10 | head -20" >> "$LOG" 2>&1
  lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID after PULL_OK; smoke10 under artifacts/DT-004/"
else
  log "PULL not OK; the box $BOX is kept ($ID) -- pull by hand, then lambda-cloud term $ID"; exit 1
fi
