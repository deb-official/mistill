#!/bin/bash
# pod.sh <role> '<command>'  (direct ssh to a DT-005 pilot pod; hosts file beside this script)
H=$(dirname "$0")/hosts; read -r _ _ ip port < <(grep "^$1 " "$H") || { echo "no pod $1"; exit 2; }
shift; exec ssh -i ~/.runpod/ssh/runpodctl-ssh-key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
  -o ConnectTimeout=20 -o ServerAliveInterval=30 -o BatchMode=yes -p "$port" "root@$ip" "$@"
