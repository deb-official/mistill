#!/bin/bash
# ON AICR: every 30 min pull the box's in-progress outputs (additive) into AICR's artifacts as insurance; stop when the box is gone.
D=${AICR_DURABLE}; B=ubuntu@${BOX_IP}; K=$HOME/.ssh/id_ed25519_lambda
RSH="ssh -i $K -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -o ConnectTimeout=30"
for i in $(seq 1 60); do
  $RSH $B true 2>/dev/null || { echo "[$(date +%T)] box unreachable"; sleep 600; continue; }
  for p in $($RSH $B 'ls -d ~/mistill/artifacts/M6own-* ~/mistill/artifacts/HD-S-Qwen3-4B__mech_fp32_l1__s0 ~/mistill/artifacts/HD-S-Qwen3-4B__mech_fp32_l0.01__s0 ~/mistill/artifacts/M6-Qwen3-4B__mech_fp32_l1__s0 ~/mistill/artifacts/M6-Qwen3-4B__mech_fp32_l0.01__s0 2>/dev/null | xargs -n1 basename'); do
    mkdir -p $D/artifacts/$p; rsync -a -r --partial --ignore-existing --exclude='*.tmp' -e "$RSH" $B:/home/ubuntu/mistill/artifacts/$p/ $D/artifacts/$p/ 2>/dev/null
  done
  echo "[$(date +%T)] snapshot: $(ls -d $D/artifacts/M6own-* 2>/dev/null | wc -l) M6own dirs, pass2 total $(ls $D/artifacts/M6own-*/*/pass2.done 2>/dev/null | wc -l)"
  sleep 1800
done
