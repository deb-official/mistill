#!/bin/bash
set -uo pipefail
HOST="${1:?Lambda IP}"
D=/scratch/saharoy_d_neu/dt018/tree
B=/home/ubuntu/mistill
KEY=$HOME/.ssh/id_ed25519_lambda
KNOWN_HOSTS=${LAMBDA_KNOWN_HOSTS:-$HOME/.ssh/known_hosts}
if [ -n "${LAMBDA_KNOWN_HOSTS:-}" ]; then
  [ -s "$KNOWN_HOSTS" ] || { echo "pinned Lambda host key is missing"; exit 1; }
  STRICT=yes
else
  STRICT=accept-new
fi
SSH="ssh -i $KEY -o BatchMode=yes -o StrictHostKeyChecking=$STRICT -o UserKnownHostsFile=$KNOWN_HOSTS -o ConnectTimeout=30 -o ServerAliveInterval=30"
PATHS="models/Qwen3-14B models/SmolLM3-3B data/mimic4/dtk data/mimic4/tr006k artifacts/TR-007 artifacts/TR-008 artifacts/HD-S-SmolLM3-3B artifacts/DT-000/targets_dtk artifacts/DT-001/targets_mech_dtk"
cd "$D"
mkdir -p artifacts/DT-018
LIST=artifacts/DT-018/inputs_smoke.sha256
[ -s "$LIST" ] || { find -L $PATHS -type f ! -name 'checkpoint.pt*' -print0 | sort -z | xargs -0 sha256sum > "$LIST.tmp" && mv "$LIST.tmp" "$LIST"; }
echo "STAGE_MANIFEST files=$(wc -l < "$LIST")"
for path in $PATHS; do
  ok=
  for attempt in 1 2 3; do
    if rsync -aRL --partial --timeout=600 -e "$SSH" --exclude 'checkpoint.pt*' "$path" "ubuntu@$HOST:$B/"; then
      ok=1
      break
    fi
    sleep 20
  done
  [ -n "$ok" ] || { echo "STAGE_FAILED $path"; exit 1; }
  echo "STAGE_COPIED $path"
done
rsync -aR -e "$SSH" "$LIST" "ubuntu@$HOST:$B/" || exit 1
if $SSH "ubuntu@$HOST" "cd $B && sha256sum --quiet -c $LIST"; then
  echo "STAGE_OK files=$(wc -l < "$LIST")"
else
  echo "STAGE_FAILED checksum_verification"
  exit 1
fi
