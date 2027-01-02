#!/bin/bash
set -euo pipefail
[ "${DT018_CALIBRATION_H100_APPROVED:-}" = 1 ] || { echo "approval required: DT018_CALIBRATION_H100_APPROVED=1"; exit 2; }
TYPE=gpu_1x_h100_pcie
RATE=3.79
MAX_SECONDS=3600
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ATTEMPT=${ATTEMPT:-a2}
[[ "$ATTEMPT" =~ ^[a-z0-9]+$ ]] || { echo "ATTEMPT must be lowercase alphanumeric"; exit 2; }
NAME=dt018-calibrate-$ATTEMPT
LOCK=${DT018_LOCK:-PLAN/locks/DT-018-CALIBRATION-A2.lock.json}
CALIBRATION_SCRIPT=${CALIBRATION_SCRIPT:-scripts/dt018/calibrate.sh}
REMOTE_RESULT=${REMOTE_RESULT:-EVENT_CALIBRATION_VERIFIED.json}
DERIVED_RESULT=${DERIVED_RESULT:-}
RESULT=${RESULT:-DT-018_EVENT_CALIBRATION_VERIFIED.json}
STATE_DIR=$HOME/lambda_launcher
STATE=$STATE_DIR/dt018_calibrate_$ATTEMPT.state
LOG=$STATE_DIR/dt018_calibrate_a2.log
KEY=$HOME/.ssh/lambda-gpu
mkdir -p "$STATE_DIR"
[ ! -s "$STATE" ] || { echo "state exists: $STATE; inspect it before rerunning"; exit 2; }
[ ! -e "$ROOT/results/$RESULT" ] || { echo "refusing to overwrite $ROOT/results/$RESULT"; exit 2; }
if [ -n "$DERIVED_RESULT" ]; then
  [ ! -e "$ROOT/results/$DERIVED_RESULT" ] || { echo "refusing to overwrite $ROOT/results/$DERIVED_RESULT"; exit 2; }
fi
if lambda-cloud ls | grep -q "$NAME"; then
  echo "$NAME already exists"
  exit 2
fi
START=$(date +%s)
ID=
WATCHDOG=
cleanup() {
  status=$?
  [ -z "$WATCHDOG" ] || kill "$WATCHDOG" 2>/dev/null || true
  if [ -n "$ID" ]; then
    lambda-cloud term "$ID" >> "$LOG" 2>&1 || true
  fi
  printf 'end %s\nelapsed_seconds %s\nexit_status %s\n' "$(date +%s)" "$(( $(date +%s) - START ))" "$status" >> "$STATE"
  trap - EXIT
  exit "$status"
}
trap cleanup EXIT
echo "launch $TYPE at \$$RATE/hour; hard cap 1 hour / \$3.79"
OUT=$(lambda-cloud launch --type "$TYPE" --name "$NAME" --keys lambda-gpu-key --wait 900 2>&1) || {
  echo "$OUT"
  if echo "$OUT" | grep -q '^launched:'; then
    ID=$(echo "$OUT" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p')
  fi
  exit 1
}
echo "$OUT"
if ! echo "$OUT" | grep -q '^ready:'; then
  ID=$(echo "$OUT" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p')
  exit 1
fi
ID=$(echo "$OUT" | sed -n 's/^ready: \([0-9a-f]*\).*/\1/p')
IP=$(echo "$OUT" | sed -n 's/.*ubuntu@\([0-9.]*\).*/\1/p')
[ -n "$ID" ] && [ -n "$IP" ] || { echo "could not parse the ready instance"; exit 1; }
printf 'id %s\nip %s\ntype %s\nrate %s\nstart %s\n' "$ID" "$IP" "$TYPE" "$RATE" "$START" > "$STATE"
REMAINING=$((MAX_SECONDS - ($(date +%s) - START)))
[ "$REMAINING" -gt 0 ] || { echo "hard cap reached during launch"; exit 1; }
(
  sleep "$REMAINING"
  lambda-cloud term "$ID" >> "$LOG" 2>&1 || true
  echo "hard_cap_reached $(date +%s)" >> "$STATE"
) &
WATCHDOG=$!
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
BOX=ubuntu@$IP
for _ in $(seq 1 30); do
  $SSHB "$BOX" true 2>/dev/null && break
  sleep 20
done
$SSHB "$BOX" true 2>/dev/null || { echo "SSH did not become ready"; exit 1; }
HOST_KEY=$(ssh-keygen -F "$IP" -f "$HOME/.ssh/known_hosts" | awk '$2 == "ssh-ed25519" {print $1, $2, $3}')
[ -n "$HOST_KEY" ] || { echo "could not pin the Lambda ED25519 host key"; exit 1; }
AICR_HOSTS=/scratch/saharoy_d_neu/dt018/lambda_host_$ATTEMPT.known_hosts
printf '%s\n' "$HOST_KEY" | ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o BatchMode=yes aicr-jump "umask 077; cat > $AICR_HOSTS" || { echo "AICR host-key pinning failed"; exit 1; }
ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o BatchMode=yes aicr-jump 'test -s "$HOME/.ssh/id_ed25519_lambda.pub"' || { echo "AICR public key is missing"; exit 1; }
ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o BatchMode=yes aicr-jump 'cat "$HOME/.ssh/id_ed25519_lambda.pub"' | \
  $SSHB "$BOX" 'umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; cat >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys' || { echo "AICR public-key authorization failed"; exit 1; }
COPYFILE_DISABLE=1 tar -cf - -C "$ROOT" --exclude='__pycache__' \
  src scripts slurm tests PLAN pyproject.toml requirements.lock.cluster.txt COMMIT \
  results/DT-018_EVENT_MULTIPLIERS.json results/DT-018_TRAINING_SMOKE.json \
  results/DT-018_EVENT_CALIBRATION_A1_AICR.json results/DT-018_EVENT_CALIBRATION_A3_H100.json | \
  $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -xf - -C ~/mistill/repo' || { echo "code and aggregate staging failed"; exit 1; }
$SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt018/setup_box.sh' || { echo "environment setup failed"; exit 1; }
$SSHB "$BOX" 'grep SETUP_DONE ~/mistill/logs/setup.log' || { echo "environment verification failed"; exit 1; }
ssh -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o BatchMode=yes aicr-jump \
  "srun -p cpu -c 4 --mem 16G -t 04:00:00 env LAMBDA_KNOWN_HOSTS=$AICR_HOSTS bash /scratch/saharoy_d_neu/dt018/repo/scripts/dt018/stage_box.sh $IP" || { echo "input staging failed"; exit 1; }
if $SSHB "$BOX" "cd ~/mistill/repo && source slurm/site-lambda.sh && export DT018_LOCK=$LOCK && bash \"$CALIBRATION_SCRIPT\" > ~/mistill/logs/calibrate.log 2>&1"; then
  STATUS=0
else
  STATUS=$?
fi
scp -i "$KEY" -o BatchMode=yes "$BOX:/home/ubuntu/mistill/artifacts/DT-018/$REMOTE_RESULT" "$ROOT/results/$RESULT"
LOCAL_HASH=$(python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ROOT/results/$RESULT")
REMOTE_HASH=$($SSHB "$BOX" "sha256sum /home/ubuntu/mistill/artifacts/DT-018/$REMOTE_RESULT | cut -d' ' -f1")
[ "$LOCAL_HASH" = "$REMOTE_HASH" ] || { echo "hash mismatch for $RESULT"; exit 1; }
printf 'aggregate_hash_verified 1\naggregate_sha256 %s\n' "$LOCAL_HASH" >> "$STATE"
if [ -n "$DERIVED_RESULT" ]; then
  scp -i "$KEY" -o BatchMode=yes "$BOX:/home/ubuntu/mistill/artifacts/DT-018/$DERIVED_RESULT" "$ROOT/results/$DERIVED_RESULT"
  DERIVED_LOCAL_HASH=$(python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ROOT/results/$DERIVED_RESULT")
  DERIVED_REMOTE_HASH=$($SSHB "$BOX" "sha256sum /home/ubuntu/mistill/artifacts/DT-018/$DERIVED_RESULT | cut -d' ' -f1")
  [ "$DERIVED_LOCAL_HASH" = "$DERIVED_REMOTE_HASH" ] || { echo "hash mismatch for $DERIVED_RESULT"; exit 1; }
  printf 'derived_hash_verified 1\nderived_sha256 %s\n' "$DERIVED_LOCAL_HASH" >> "$STATE"
fi
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(json.dumps({"PASS":r.get("PASS"),"doses":{k:v.get("PASS") for k,v in r.get("doses",{}).items()}})); sys.exit(0 if r.get("PASS") else 1)' "$ROOT/results/$RESULT"
[ "$STATUS" = 0 ] || exit "$STATUS"
echo "DT018_CALIBRATION_H100_VERIFIED elapsed_seconds=$(( $(date +%s) - START ))"
