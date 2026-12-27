#!/bin/bash
set -euo pipefail
[ "${DT018_SMOKE_APPROVED:-}" = 1 ] || { echo "approval required"; exit 2; }
ID=${1:?existing instance id}
IP=${2:?existing instance IP}
LOCK=${DT018_SMOKE_LOCK:?set the smoke recovery lock}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
KEY=$HOME/.ssh/lambda-gpu
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30"
BOX=ubuntu@$IP
COPYFILE_DISABLE=1 tar -cf - -C "$ROOT" --exclude='.env' --exclude='*/.env' --exclude='*.pem' --exclude='*.key' --exclude='__pycache__' \
  src scripts slurm tests PLAN pyproject.toml requirements.lock.cluster.txt COMMIT | \
  $SSHB "$BOX" 'tar -xf - -C ~/mistill/repo'
$SSHB "$BOX" "cd ~/mistill/repo && \"\$HOME/mistill/envs/mistill/bin/python\" scripts/dt007/lock.py check --lock $LOCK --repo ."
$SSHB "$BOX" '"$HOME/mistill/envs/mistill/bin/python" ~/mistill/repo/scripts/dt018/recover_smoke_runs.py --runs ~/mistill/artifacts/DT-018/runs'
$SSHB "$BOX" 'if [ -f ~/mistill/artifacts/DT-018/smoke/finish_exit ]; then mv ~/mistill/artifacts/DT-018/smoke/finish_exit ~/mistill/artifacts/DT-018/smoke/finish_exit_a5; fi'
$SSHB "$BOX" "cd ~/mistill/repo && DT018_LOCK=$LOCK setsid nohup bash scripts/dt018/finish_smoke.sh > ~/mistill/logs/finish_smoke_a6.log 2>&1 < /dev/null &"
DEADLINE=$((SECONDS + 5400))
while [ "$SECONDS" -lt "$DEADLINE" ]; do
  if $SSHB "$BOX" 'test -f ~/mistill/artifacts/DT-018/smoke/finish_exit' 2>/dev/null; then
    STATUS=$($SSHB "$BOX" 'cat ~/mistill/artifacts/DT-018/smoke/finish_exit')
    break
  fi
  sleep 120
done
[ "${STATUS:-timeout}" = 0 ] || { echo "smoke recovery failed with status ${STATUS:-timeout}; the external termination watchdog remains active"; exit 1; }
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
