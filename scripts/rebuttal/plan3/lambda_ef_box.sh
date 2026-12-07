#!/bin/bash
# lambda_ef_box.sh <arm> <I/N> -- ON THE LAPTOP (nohup): rent ONE 1x H100 80 GB box (PCIe or SXM5, any region; loop until
# stock), set it up (scripts/dt002/lambda_setup.sh), stage the inputs from AICR (stage_box.sh: the arm's weights, its nominated
# head sets, the pilot's original + flipped condition sets, the development notes + teacher traces for the reference means,
# cases.jsonl + the approval ledger -- never the approval sheet), run ONE SHARD of the DT-003 A1 HF causal half
# (box_ef_hf.sh: ef_arm.sbatch STAGE=hf, PROMPT_CACHE=fresh, DRAWS 1, N 4, decode regime), pull it back to AICR
# (pull_ef_box.sh into <tag>/hf_shards/<arm>/shard<I>/, containment-verified), terminate. A failure before the run starts
# terminates the box at once (idle-burn lesson); a failure after it keeps the box for a manual pull and says so. State
# file makes it resumable. Log ~/lambda_launcher/ef_box_<arm>_<I>.log; the 4-hourly refresh reads it.
# NEVER edit this file while instances run (bash reads by byte offset): copy, edit, then kill and restart each instance --
# the state file makes a restart resume at the right stage.
#   nohup bash scripts/rebuttal/plan3/lambda_ef_box.sh teacher 0/2 >/dev/null 2>&1 &
set -uo pipefail
A="${1:?arm}"; SH="${2:?shard I/N}"; I=${SH%%/*}; TYPES="${TYPES:-gpu_1x_h100_pcie,gpu_1x_h100_sxm5}"
TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"
export PATH=$HOME/.local/bin:$PATH LAMBDA_MAX_PRICE="${LAMBDA_MAX_PRICE:-4.5}"
LOG=~/lambda_launcher/ef_box_${A}_$I.log; ST=~/lambda_launcher/ef_box_${A}_$I.state; touch "$ST"
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 aicr-jump"; REPO=~/research/code/mistill; KEY=~/.ssh/lambda-gpu
AREPO=${AICR_DURABLE}/repo
case "$A" in
  teacher) WEIGHTS="models/Qwen3-14B"; SETS="artifacts/HD-002/head_sets_contrast.json" ;;
  *)       WEIGHTS="artifacts/DT-001/runs/$A/final"; SETS="artifacts/HD-S-$A/head_sets_contrast.json" ;;
esac
STAGE_PATHS="$WEIGHTS $SETS data/mimic4/${PREFIX}_original data/mimic4/${PREFIX}_flipped data/mimic4/tr006k artifacts/TR-007 artifacts/REBUTTAL/A1/$TAG/cases.jsonl artifacts/REBUTTAL/A1/$TAG/approval_ledger.csv artifacts/REBUTTAL/A1/$TAG/ref_means"   # ref_means = the FIXED development means (lock §1b item 6); staged so ef_arm.sbatch never recomputes them
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "orchestrator start pid $$ for $A shard $SH (tag $TAG; types $TYPES; max \$$LAMBDA_MAX_PRICE/h)"
if ! grep -q "^ip " "$ST"; then
  while :; do
    for T in $(echo "$TYPES" | tr ',' ' '); do
      out=$(lambda-cloud launch --type "$T" --name "dt003-ef-${A//__/-}-$I" --keys lambda-gpu-key --wait 900 2>&1)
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
die_term() { log "FAILED before the run: $*; saving the box logs and terminating $ID"; $SSHB "$BOX" 'tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/ef_box_${A}_$I.boxlogs.tgz 2>/dev/null; lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID"; exit 1; }
for i in $(seq 1 30); do $SSHB "$BOX" true 2>/dev/null && break; sleep 20; done
$SSHB "$BOX" true 2>/dev/null || die_term "ssh never came up"
log "box up: $($SSHB "$BOX" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1; lscpu | grep "Model name" | head -1' 2>/dev/null | tr '\n' ' ')"
if ! grep -q "^setup" "$ST"; then
  (cd "$REPO" && git archive --format=tar HEAD) | $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -x -C ~/mistill/repo' || die_term "repo archive push"
  $SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt002/lambda_setup.sh' >/dev/null 2>&1 || true
  $SSHB "$BOX" 'grep -q SETUP_DONE ~/mistill/logs/setup.log' || die_term "setup did not finish (setup.log saved)"
  echo "setup $(date +%s)" >> "$ST"; log "setup done: $($SSHB "$BOX" 'grep -E "1-core loop|env torch" ~/mistill/logs/setup.log | tail -2' 2>/dev/null | tr '\n' ' | ')"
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
  $SSHB "$BOX" "cd ~/mistill/repo && (TAG=$TAG PREFIX=$PREFIX setsid nohup bash scripts/rebuttal/plan3/box_ef_hf.sh $A $SH > ~/mistill/logs/ef_hf_${A}_$I.box.log 2>&1 &)" || die_term "could not start the runner"
  echo "started $(date +%s)" >> "$ST"; log "runner started on the box"
fi
while :; do
  st=$($SSHB "$BOX" "ls ~/mistill/logs 2>/dev/null | grep -E '^ef_hf_${A}_$I\.(done|failed)$' | tr '\n' ' '; echo -n 'slots '; wc -l < ~/mistill/artifacts/REBUTTAL/A1/$TAG/hf/$A/timing.jsonl 2>/dev/null || echo 0; grep -E 'generations to do|\] \[[0-9]+/[0-9]+\]|ref means|Traceback|Error' ~/mistill/logs/ef_hf_${A}_$I.log 2>/dev/null | tail -1 | cut -c1-200" 2>/dev/null | tr '\n' ' ')
  log "box: ${st:-no state yet}"
  if echo "$st" | grep -q "ef_hf_${A}_$I.failed"; then log "runner FAILED on the box (see ~/mistill/logs on $BOX); box $ID KEPT for inspection -- terminate by hand after pulling logs"; exit 1; fi
  echo "$st" | grep -q "ef_hf_${A}_$I.done" && break
  sleep 900
done
out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/rebuttal/plan3/pull_ef_box.sh $BOX $A $I $TAG 2>&1 | tail -8"); log "pull: $(echo "$out" | tr '\n' ' | ')"
echo "$out" | grep -q PULL_OK || { log "pull incomplete; box $ID KEPT for a manual pull"; exit 1; }
lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID after the verified pull"
log "DONE $A shard $SH"
