# sync the evaluation env (opd) to Explorer's exact package list (/workspace/explorer_opd.txt); log /workspace/mistill/logs/opd_sync.log
export PATH=$HOME/.local/bin:$PATH; cd /workspace/mistill
{ uv pip sync --python envs/opd/bin/python /workspace/explorer_opd.txt --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match \
  && uv pip freeze --python envs/opd/bin/python | sort > /workspace/pod_opd_after.txt \
  && { diff /workspace/explorer_opd.txt /workspace/pod_opd_after.txt > /workspace/opd_diff.txt && echo "OPD_SYNC_IDENTICAL $(wc -l < /workspace/pod_opd_after.txt)" || echo "OPD_SYNC_DIFF $(grep -c '^[<>]' /workspace/opd_diff.txt)"; }; \
  ln -sf /workspace/mistill/envs/opd/bin/ninja /usr/local/bin/ninja; echo "ninja: $(command -v ninja) $(ninja --version)"; } >> logs/opd_sync.log 2>&1
