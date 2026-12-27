#!/bin/bash
set -euo pipefail
[ "${DT018_SMOKE_APPROVED:-}" = 1 ] || { echo "approval required: DT018_SMOKE_APPROVED=1"; exit 2; }
TYPE=gpu_1x_h100_pcie
RATE=3.79
MAX_HOURS=${MAX_HOURS:-6}
MAX_SECONDS=$((MAX_HOURS * 3600))
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ATTEMPT=${ATTEMPT:-a2}
[[ "$ATTEMPT" =~ ^[a-z0-9]+$ ]] || { echo "ATTEMPT must be lowercase alphanumeric"; exit 2; }
NAME=dt018-smoke-$ATTEMPT
STATE_DIR=$HOME/lambda_launcher
STATE=$STATE_DIR/dt018_smoke_$ATTEMPT.state
LOG=$STATE_DIR/dt018_smoke_$ATTEMPT.log
KEY=$HOME/.ssh/lambda-gpu
mkdir -p "$STATE_DIR"
[ ! -s "$STATE" ] || { echo "state exists: $STATE; inspect it before rerunning"; exit 2; }
if lambda-cloud ls | grep -q "$NAME"; then
  echo "$NAME already exists"
  exit 2
fi
START=$(date +%s)
echo "launch $TYPE at \$$RATE/hour; hard cap $MAX_HOURS hours / \$$($ROOT/.venv/bin/python -c "print(f'{$RATE * $MAX_HOURS:.2f}')")"
OUT=$(lambda-cloud launch --type "$TYPE" --name "$NAME" --keys lambda-gpu-key --wait 900 2>&1) || {
  echo "$OUT"
  if echo "$OUT" | grep -q '^launched:'; then
    ID=$(echo "$OUT" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p')
    [ -z "$ID" ] || lambda-cloud term "$ID"
  fi
  exit 1
}
echo "$OUT"
if ! echo "$OUT" | grep -q '^ready:'; then
  ID=$(echo "$OUT" | sed -n 's/^launched: \([0-9a-f]*\).*/\1/p')
  [ -z "$ID" ] || lambda-cloud term "$ID"
  exit 1
fi
ID=$(echo "$OUT" | sed -n 's/^ready: \([0-9a-f]*\).*/\1/p')
IP=$(echo "$OUT" | sed -n 's/.*ubuntu@\([0-9.]*\).*/\1/p')
[ -n "$ID" ] && [ -n "$IP" ] || { echo "could not parse the ready instance"; exit 1; }
printf 'id %s\nip %s\ntype %s\nrate %s\nstart %s\n' "$ID" "$IP" "$TYPE" "$RATE" "$START" > "$STATE"
(
  sleep "$MAX_SECONDS"
  lambda-cloud term "$ID" >> "$LOG" 2>&1 || true
  echo "hard_cap_reached $(date +%s)" >> "$STATE"
) &
WATCHDOG=$!
cleanup() { kill "$WATCHDOG" 2>/dev/null || true; }
trap cleanup EXIT
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
BOX=ubuntu@$IP
fail_early() {
  echo "$*; terminating $ID"
  printf 'end %s\nelapsed_seconds %s\nfailure %s\n' "$(date +%s)" "$(( $(date +%s) - START ))" "$*" >> "$STATE"
  lambda-cloud term "$ID"
  exit 1
}
for _ in $(seq 1 30); do
  $SSHB "$BOX" true 2>/dev/null && break
  sleep 20
done
$SSHB "$BOX" true 2>/dev/null || fail_early "SSH did not become ready"
ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump 'test -s "$HOME/.ssh/id_ed25519_lambda.pub"' || fail_early "AICR public key is missing"
ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump 'cat "$HOME/.ssh/id_ed25519_lambda.pub"' | \
  $SSHB "$BOX" 'umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; cat >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys' || fail_early "AICR public-key authorization failed"
COPYFILE_DISABLE=1 tar -cf - -C "$ROOT" --exclude='.env' --exclude='*/.env' --exclude='*.pem' --exclude='*.key' --exclude='__pycache__' \
  src scripts slurm tests PLAN pyproject.toml requirements.lock.cluster.txt COMMIT | \
  $SSHB "$BOX" 'mkdir -p ~/mistill/repo && tar -xf - -C ~/mistill/repo' || fail_early "code staging failed"
$SSHB "$BOX" 'bash ~/mistill/repo/scripts/dt018/setup_box.sh' || fail_early "environment setup failed"
$SSHB "$BOX" 'grep SETUP_DONE ~/mistill/logs/setup.log' || fail_early "environment verification failed"
ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump \
  "srun -p cpu -c 4 --mem 16G -t 04:00:00 bash /scratch/saharoy_d_neu/dt018/repo/scripts/dt018/stage_box.sh $IP" || fail_early "input staging failed"
$SSHB "$BOX" "cd ~/mistill/repo && DT018_LOCK=${DT018_LOCK:-PLAN/locks/DT-018-SMOKE-A2.lock.json} setsid nohup bash scripts/dt018/smoke.sh > ~/mistill/logs/smoke.log 2>&1 < /dev/null &" || fail_early "smoke launch failed"
echo "started $(date +%s)" >> "$STATE"
while true; do
  if $SSHB "$BOX" 'test -f ~/mistill/artifacts/DT-018/smoke/exit' 2>/dev/null; then
    STATUS=$($SSHB "$BOX" 'cat ~/mistill/artifacts/DT-018/smoke/exit')
    break
  fi
  if [ $(( $(date +%s) - START )) -ge "$MAX_SECONDS" ]; then
    echo "hard cap reached; smoke results were not complete"
    exit 1
  fi
  sleep 120
done
[ "$STATUS" = 0 ] || { echo "smoke failed with status $STATUS; instance remains until the hard cap for inspection"; exit 1; }
RESULTS=$ROOT/results
mkdir -p "$RESULTS"
for FILE in TRAINING_SMOKE.json INTERVENTION_SMOKE.json; do
  scp -i "$KEY" -o BatchMode=yes "$BOX:/home/ubuntu/mistill/artifacts/DT-018/smoke/$FILE" "$RESULTS/DT-018_$FILE"
  LOCAL_HASH=$($ROOT/.venv/bin/python -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$RESULTS/DT-018_$FILE")
  REMOTE_HASH=$($SSHB "$BOX" "sha256sum /home/ubuntu/mistill/artifacts/DT-018/smoke/$FILE | cut -d' ' -f1")
  [ "$LOCAL_HASH" = "$REMOTE_HASH" ] || { echo "hash mismatch for $FILE; instance remains until the hard cap"; exit 1; }
done
END=$(date +%s)
printf 'end %s\nelapsed_seconds %s\nsmoke_verified 1\n' "$END" "$((END - START))" >> "$STATE"
lambda-cloud term "$ID"
echo "DT018_SMOKE_VERIFIED elapsed_seconds=$((END - START)) estimated_charge=\$$($ROOT/.venv/bin/python -c "print(f'{($END - $START) * $RATE / 3600:.2f}')")"
