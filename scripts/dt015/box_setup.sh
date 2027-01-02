#!/bin/bash
# DT-015 box setup (Lambda 1x H100 PCIe, PLAN/DT-015-PLACEBO-R6.md amendment 3): the xfer route capped at MTU 1500, the
# cluster push keys authorised, uv + envs/mistill (requirements.lock.cluster.txt) + envs/opd (vLLM,
# requirements.lock.opd.cu129.txt), ninja on the PATH for vLLM's JIT. Own tree ~/dt015/mistill (repo/ = git archive).
#   bash ~/dt015/mistill/repo/scripts/dt015/box_setup.sh > ~/dt015/mistill/logs/setup.log 2>&1
set -uo pipefail
D=$HOME/dt015/mistill; mkdir -p $D/logs $D/envs $D/hf_home
_site_local=$D/repo/slurm/site.local.sh; [ -f "$_site_local" ] && source "$_site_local"
read -r XFER_ROUTE_IP _ <<< "${XFER_ROUTE_IPS:?set XFER_ROUTE_IPS in slurm/site.local.sh}"
R=$(ip route get "$XFER_ROUTE_IP"); GW=$(echo "$R" | sed -n 's/.* via \([0-9.]*\).*/\1/p'); DEV=$(echo "$R" | sed -n 's/.* dev \([^ ]*\).*/\1/p')
sudo ip route replace "$XFER_ROUTE_IP/32" via "$GW" dev "$DEV" mtu lock 1500 && echo "MTU capped via $GW $DEV"
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; }
export PATH=$HOME/.local/bin:$PATH
[ -x $D/envs/mistill/bin/python ] || uv venv -q --python 3.11 $D/envs/mistill
uv pip install -q --python $D/envs/mistill/bin/python -r $D/repo/requirements.lock.cluster.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match && echo "ENV mistill OK"
[ -x $D/envs/opd/bin/python ] || uv venv -q --python 3.11 $D/envs/opd
uv pip install -q --python $D/envs/opd/bin/python -r $D/repo/requirements.lock.opd.cu129.txt \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match && echo "ENV opd OK"
[ -x $D/envs/opd/bin/ninja ] || uv pip install -q --python $D/envs/opd/bin/python ninja
sudo ln -sf $D/envs/opd/bin/ninja /usr/local/bin/ninja; command -v ninja && echo "NINJA OK"
$D/envs/opd/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
echo "SETUP_DONE $(date -u +%H:%M:%SZ)"
