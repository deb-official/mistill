#!/bin/bash
set -euo pipefail
[ "${DT018_SMOKE_APPROVED:-}" = 1 ] || { echo "approval required"; exit 2; }
ID=${1:?existing instance id}
IP=${2:?existing instance IP}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
KEY=$HOME/.ssh/lambda-gpu
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
BOX=ubuntu@$IP
COPYFILE_DISABLE=1 tar -cf - -C "$ROOT" --exclude='.env' --exclude='*/.env' --exclude='*.pem' --exclude='*.key' --exclude='__pycache__' \
  src scripts slurm tests PLAN pyproject.toml requirements.lock.cluster.txt COMMIT | \
  $SSHB "$BOX" 'tar -xf - -C ~/mistill/repo'
$SSHB "$BOX" 'cd ~/mistill/repo && "$HOME/mistill/envs/mistill/bin/python" scripts/dt007/lock.py check --lock PLAN/locks/DT-018-SMOKE-A4.lock.json --repo .'
$SSHB "$BOX" 'cd ~/mistill && if [ -d artifacts/DT-018/smoke ]; then mv artifacts/DT-018/smoke artifacts/DT-018/smoke_failed_a2; fi'
$SSHB "$BOX" 'cd ~/mistill/repo && DT018_LOCK=PLAN/locks/DT-018-SMOKE-A4.lock.json setsid nohup bash scripts/dt018/smoke.sh > ~/mistill/logs/smoke.log 2>&1 < /dev/null &'
while true; do
  if $SSHB "$BOX" 'test -f ~/mistill/artifacts/DT-018/smoke/exit' 2>/dev/null; then
    STATUS=$($SSHB "$BOX" 'cat ~/mistill/artifacts/DT-018/smoke/exit')
    break
  fi
  sleep 120
done
[ "$STATUS" = 0 ] || { echo "smoke failed with status $STATUS; the external termination watchdog remains active"; exit 1; }
mkdir -p "$ROOT/results"
for FILE in TRAINING_SMOKE.json INTERVENTION_SMOKE.json; do
  [ ! -e "$ROOT/results/DT-018_$FILE" ] || { echo "refusing to overwrite local $FILE"; exit 1; }
  scp -i "$KEY" -o BatchMode=yes "$BOX:/home/ubuntu/mistill/artifacts/DT-018/smoke/$FILE" "$ROOT/results/DT-018_$FILE"
  LOCAL_HASH=$($ROOT/.venv/bin/python -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ROOT/results/DT-018_$FILE")
  REMOTE_HASH=$($SSHB "$BOX" "sha256sum /home/ubuntu/mistill/artifacts/DT-018/smoke/$FILE | cut -d' ' -f1")
  [ "$LOCAL_HASH" = "$REMOTE_HASH" ] || { echo "hash mismatch for $FILE"; exit 1; }
done
lambda-cloud term "$ID"
echo "DT018_SMOKE_VERIFIED"
