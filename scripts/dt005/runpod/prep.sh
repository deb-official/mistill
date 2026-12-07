set -uo pipefail
mkdir -p /workspace/mistill/repo ${EXPLORER_PROJECT}
[ -L ${EXPLORER_DURABLE} ] || ln -sfn /workspace/mistill ${EXPLORER_DURABLE}
[ -e /root/mistill ] || ln -sfn /workspace/mistill /root/mistill
echo "layout: $(readlink ${EXPLORER_DURABLE}) $(readlink /root/mistill)"
