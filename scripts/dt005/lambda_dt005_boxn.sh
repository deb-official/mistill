#!/bin/bash
# lambda_dt005_boxn.sh -- (per-TAG paths: log, state and step queue are ~/lambda_launcher/dt005_<TAG>.*, dt005_steps_<TAG>/) ON THE LAPTOP (nohup): one Lambda x86 box for the DT-005 screen's GPU steps when AICR's queue would hold a
# READY batch past the routing rule's 30-45 min. Launch loop over TYPES until stock appears (it rotates); setup with
# scripts/dt002/lambda_setup.sh (envs mistill + opd, Qwen3-4B from HF, MTU cap, AICR's pull key); stage STAGE_PATHS from AICR
# (scripts/dt002/stage_box.sh, containment-verified); start box_queue_runner.sh; copy every steps file in ~/lambda_launcher/dt005_steps/
# into the box queue as it appears (add work by dropping NEW files there); snapshot-pull every 30 min (AICR side, pull_box.sh);
# when the box queue has been IDLE for IDLE_MAX seconds AND no step file is waiting, final pull -> PULL_OK -> terminate. A failure
# before staging terminates at once (idle-burn lesson). State file -> resumable. Log ~/lambda_launcher/dt005_box.log.
# NEVER edit this file while it runs (bash reads by byte offset).
set -uo pipefail
TYPES="${TYPES:-gpu_1x_h100_sxm5,gpu_1x_h100_pcie}"; IDLE_MAX="${IDLE_MAX:-2400}"; TAG="${TAG:-box1}"
STAGE_PATHS="${STAGE_PATHS:-models/Qwen3-14B models/encoders/gte-large data/eurlex57k/screen data/wikiseealso/screen_v1}"
PULL_PATHS="${PULL_PATHS:-artifacts/DT-005 data/wikiseealso/screen_v1 data/eurlex57k/screen}"
export PATH=$HOME/.local/bin:$PATH LAMBDA_MAX_PRICE="${LAMBDA_MAX_PRICE:-4.5}"
L=~/lambda_launcher; mkdir -p $L/dt005_steps_${TAG} $L/dt005_steps_sent_${TAG}; LOG=$L/dt005_${TAG}.log; ST=$L/dt005_${TAG}.state; touch "$ST"
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 aicr-jump"; REPO=~/research/code/mistill; KEY=~/.ssh/lambda-gpu
AREPO=${AICR_DURABLE}/repo
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "orchestrator start pid $$ (types $TYPES; max \$$LAMBDA_MAX_PRICE/h; tag $TAG)"
if ! grep -q "^ip " "$ST"; then
  while :; do
    for T in $(echo "$TYPES" | tr ',' ' '); do
      out=$(lambda-cloud launch --type "$T" --name "dt005-$TAG" --keys lambda-gpu-key --wait 900 2>&1)
      if echo "$out" | grep -q '^ready:'; then
        id=$(echo "$out" | sed -n 's/^ready: \([0-9a-f]*\).*/\1/p'); ip=$(echo "$out" | sed -n 's/.*ubuntu@\([0-9.]*\).*/\1/p')
        printf 'id %s\nip %s\ntype %s\n' "$id" "$ip" "$T" >> "$ST"; log "LAUNCHED $id $ip $T"; break 2
      fi
      if echo "$out" | grep -q '^launched:'; then
        id=$(echo "$out" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p'); log "launched $id but not ready within 900 s; terminating it"
        [ -n "$id" ] && lambda-cloud term "$id" >> "$LOG" 2>&1
      fi
    done
    sleep 60
  done
fi
ID=$(awk '$1=="id"{print $2}' "$ST" | tail -1); IP=$(awk '$1=="ip"{print $2}' "$ST" | tail -1); BOX="ubuntu@$IP"
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
die_term() { log "FAILED before work started: $*; saving logs and terminating $ID"; $SSHB "$BOX" 'tar czf - -C ~/mistill logs 2>/dev/null' > $L/dt005_${TAG}.boxlogs.tgz 2>/dev/null; lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID"; exit 1; }
for i in $(seq 1 30); do $SSHB "$BOX" true 2>/dev/null && break; sleep 20; done
$SSHB "$BOX" true 2>/dev/null || die_term "ssh never came up"
log "box up: $($SSHB "$BOX" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1; lscpu | grep "Model name" | head -1' 2>/dev/null | tr '\n' ' ')"
if ! grep -q "^setup" "$ST"; then
  (cd "$REPO" && git archive --format=tar HEAD) | $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -x -C ~/mistill/repo' || die_term "repo archive push"
  $SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt002/lambda_setup.sh' >/dev/null 2>&1 || true
  $SSHB "$BOX" 'grep -q SETUP_DONE ~/mistill/logs/setup.log' || die_term "setup did not finish (setup.log saved)"
  echo "setup $(date +%s)" >> "$ST"; log "setup done: $($SSHB "$BOX" 'grep -E "1-core loop|ninja:|env torch|opd env|shard-1" ~/mistill/logs/setup.log | tail -5' 2>/dev/null | tr '\n' ' | ')"
fi
if ! grep -q "^staged" "$ST"; then
  for try in 1 2 3; do
    out=$($AICR "cd $AREPO && bash scripts/dt002/stage_box.sh $BOX $STAGE_PATHS 2>&1 | tail -8")
    log "stage (try $try): $(echo "$out" | tr '\n' ' | ')"; echo "$out" | grep -q STAGE_OK && break; sleep 60
  done
  echo "$out" | grep -q STAGE_OK || die_term "staging incomplete"
  echo "staged $(date +%s)" >> "$ST"
fi
if ! grep -q "^runner" "$ST"; then
  $SSHB "$BOX" 'cp ~/mistill/repo/scripts/dt005/box_queue_runner.sh ~/ && (setsid nohup bash ~/box_queue_runner.sh > /dev/null 2>&1 &)' || die_term "runner start"
  echo "runner $(date +%s)" >> "$ST"; log "queue runner started"
fi
last_snap=$(date +%s)
while :; do
  for f in $(ls $L/dt005_steps_${TAG}/*.sh 2>/dev/null | sort); do
    if scp -q -i $KEY -o ConnectTimeout=30 "$f" "$BOX:queue/$(basename $f)"; then mv "$f" $L/dt005_steps_sent_${TAG}/; log "queued $(basename $f)"; fi
  done
  state=$($SSHB "$BOX" 'cat ~/queue/STATE 2>/dev/null; ls ~/queue/*.sh 2>/dev/null | wc -l' 2>/dev/null | tr '\n' ' ')
  now=$(date +%s)
  if [ $(( now - last_snap )) -ge 1800 ]; then
    out=$($AICR "cd $AREPO && bash scripts/dt005/pull_box.sh $BOX $TAG $PULL_PATHS 2>&1 | tail -6"); log "snapshot: $(echo "$out" | tr '\n' ' | ')"; last_snap=$now
  fi
  if echo "$state" | grep -q '^IDLE' && [ -z "$(ls $L/dt005_steps_${TAG}/*.sh 2>/dev/null)" ]; then
    since=$(echo "$state" | awk '{print $2}'); waiting=$(echo "$state" | awk '{print $NF}')
    if [ "$waiting" = "0" ] && [ $(( now - since )) -ge "$IDLE_MAX" ]; then
      out=$($AICR "cd $AREPO && bash scripts/dt005/pull_box.sh $BOX $TAG $PULL_PATHS 2>&1 | tail -8"); log "final pull: $(echo "$out" | tr '\n' ' | ')"
      if echo "$out" | grep -q PULL_OK; then lambda-cloud term "$ID" >> "$LOG" 2>&1; log "TERMINATED $ID after verified pull"; echo "terminated $(date +%s)" >> "$ST"; exit 0; fi
      log "final pull incomplete -- box kept; retrying in 10 min"; sleep 600
    fi
  fi
  sleep 120
done
