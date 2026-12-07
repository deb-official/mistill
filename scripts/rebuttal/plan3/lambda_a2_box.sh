#!/bin/bash
# lambda_a2_box.sh <arm> <lambda> -- ON THE LAPTOP (nohup): rent ONE 1x H100 (SXM5 or PCIe, any region; loop until stock, the
# user's rule: stock rotates by the minute), set it up (scripts/dt002/lambda_setup.sh), stage the inputs from AICR (direct;
# stage_box.sh), run one DT-003 A2 cell (box_a2_run.sh: training + validation eval), pull it back to AICR's canonical paths
# (pull_a2_box.sh, containment-verified), push to Explorer, terminate. A failure before the training starts terminates the
# box at once (idle-burn lesson); a failure after it keeps the box for a manual pull and says so. State file makes it
# resumable. Log ~/lambda_launcher/a2_box_<arm>.log; the 4-hourly refresh reads it.
# NEVER edit this file while instances run (bash reads by byte offset): copy, edit, then kill and restart each instance -- the
# state file makes a restart resume at the right stage (LOGBOOK §8, 2026-10-15).
#   nohup bash scripts/rebuttal/plan3/lambda_a2_box.sh Qwen3-4B__mech_l0.03__s0 0.03 >/dev/null 2>&1 &
#   picks stage: SEED=1 EVAL_SPLIT=test nohup bash scripts/rebuttal/plan3/lambda_a2_box.sh Qwen3-4B__mech_l<pick>__s1 <pick> ... (test eval unsuffixed)
#                SEED=0 EVAL_SPLIT=test ... <arm>__s0 <pick>  -> the s0 TEST eval lands as <arm>__s0_test (its unsuffixed dir is the val eval)
set -uo pipefail
A="${1:?arm}"; L="${2:?lambda}"; TYPES="${TYPES:-gpu_1x_h100_sxm5,gpu_1x_h100_pcie}"
SEED="${SEED:-0}"; EVAL_SPLIT="${EVAL_SPLIT:-val}"; EXTRA_STAGE=""; [ "$EVAL_SPLIT" = test ] && EXTRA_STAGE="artifacts/DT-000/las_sim/final"
# seed 0's TEST eval reuses the trained run: stage its run dir (done + final/) so box_a2_run.sh skips the training (fixed 03:45 ET Oct 16;
# before this the s0-test path would have retrained seed 0 on the box)
[ "$EVAL_SPLIT" = test ] && [ "$SEED" = 0 ] && EXTRA_STAGE="$EXTRA_STAGE artifacts/DT-001/runs/$A"
EVNAME="$A"; [ "$EVAL_SPLIT" = test ] && [ "$SEED" = 0 ] && EVNAME="${A}_test"
export PATH=$HOME/.local/bin:$PATH LAMBDA_MAX_PRICE="${LAMBDA_MAX_PRICE:-4.5}"
LOG=~/lambda_launcher/a2_box_$A.log; ST=~/lambda_launcher/a2_box_$A.state; touch "$ST"
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 aicr-jump"; REPO=~/research/code/mistill; KEY=~/.ssh/lambda-gpu
AREPO=${AICR_DURABLE}/repo
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "orchestrator start pid $$ for $A (lambda $L; types $TYPES; max \$$LAMBDA_MAX_PRICE/h)"
if ! grep -q "^ip " "$ST"; then
  while :; do
    for T in $(echo "$TYPES" | tr ',' ' '); do
      out=$(lambda-cloud launch --type "$T" --name "dt003-${A//__/-}" --keys lambda-gpu-key --wait 900 2>&1)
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
die_term() { log "FAILED before training: $*; saving the box logs and terminating $ID"; $SSHB "$BOX" 'tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/a2_box_$A.boxlogs.tgz 2>/dev/null; lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID"; exit 1; }
for i in $(seq 1 30); do $SSHB "$BOX" true 2>/dev/null && break; sleep 20; done
$SSHB "$BOX" true 2>/dev/null || die_term "ssh never came up"
log "box up: $($SSHB "$BOX" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1; lscpu | grep "Model name" | head -1' 2>/dev/null | tr '\n' ' ')"
if ! grep -q "^setup" "$ST"; then
  (cd "$REPO" && git archive --format=tar HEAD) | $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -x -C ~/mistill/repo' || die_term "repo archive push"
  $SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt002/lambda_setup.sh' >/dev/null 2>&1 || true
  $SSHB "$BOX" 'grep -q SETUP_DONE ~/mistill/logs/setup.log' || die_term "setup did not finish (setup.log saved)"
  $SSHB "$BOX" 'export PATH=$HOME/.local/bin:$PATH; cd ~/mistill && { [ -f models/Qwen3-14B/tokenizer.json ] || hf download Qwen/Qwen3-14B --exclude "*.safetensors" --local-dir models/Qwen3-14B >/dev/null 2>&1; }; test -f models/Qwen3-14B/tokenizer.json' || die_term "teacher tokenizer download"
  echo "setup $(date +%s)" >> "$ST"; log "setup done: $($SSHB "$BOX" 'grep -E "1-core loop|ninja:|env torch|opd env" ~/mistill/logs/setup.log | tail -4' 2>/dev/null | tr '\n' ' | ')"
fi
if ! grep -q "^staged" "$ST"; then
  # 3 tries: the 18:02 ET Oct 15 failure was an EMPTY staging result (the AICR login-node session dropped mid-rsync under load 28;
  # rsync --partial resumes), so one dropped session must not cost a box (LOGBOOK run record 19:23 ET)
  for try in 1 2 3; do
    out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/dt002/stage_box.sh $BOX data/mimic4/dtk data/mimic4/tr006k data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv artifacts/TR-008 artifacts/TR-007 artifacts/DT-000/targets_dtk artifacts/DT-001/targets_mech_dtk artifacts/HD-S-Qwen3-4B $EXTRA_STAGE 2>&1 | tail -12")
    log "stage (try $try): $(echo "$out" | tr '\n' ' | ')"; echo "$out" | grep -q STAGE_OK && break; sleep 60
  done
  echo "$out" | grep -q STAGE_OK || die_term "staging incomplete after 3 tries"
  echo "staged $(date +%s)" >> "$ST"
fi
if ! grep -q "^started" "$ST"; then
  $SSHB "$BOX" "cd ~/mistill/repo && (SEED=$SEED EVAL_SPLIT=$EVAL_SPLIT setsid nohup bash scripts/rebuttal/plan3/box_a2_run.sh $A $L > ~/mistill/logs/$A.box.log 2>&1 &)" || die_term "could not start the runner"
  echo "started $(date +%s)" >> "$ST"; log "runner started on the box"
fi
while :; do
  st=$($SSHB "$BOX" "ls ~/mistill/logs 2>/dev/null | grep -E '^$A\.(train_done|eval_done|failed)$' | tr '\n' ' '; tail -1 ~/mistill/artifacts/DT-001/runs/$A/metrics.jsonl 2>/dev/null | cut -c1-220" 2>/dev/null)
  log "box: ${st:-no state yet}"
  if echo "$st" | grep -q "$A.failed"; then log "runner FAILED on the box (see ~/mistill/logs on $BOX); box $ID KEPT for inspection -- terminate by hand after pulling logs"; exit 1; fi
  echo "$st" | grep -q "$A.eval_done" && break
  sleep 1800
done
out=$($AICR "cd $AREPO && EVNAME=$EVNAME bash scripts/rebuttal/plan3/pull_a2_box.sh $BOX $A 2>&1 | tail -8"); log "pull: $(echo "$out" | tr '\n' ' | ')"
echo "$out" | grep -q PULL_OK || { log "pull incomplete; box $ID KEPT for a manual pull"; exit 1; }
lambda-cloud term "$ID" >> "$LOG" 2>&1; log "terminated $ID after the verified pull"
$AICR "bash ~/push_explorer_tree.sh artifacts/DT-001/runs/$A artifacts/DT-001/eval/$EVNAME 2>&1 | tail -3" >> "$LOG" 2>&1
log "DONE $A"
