# Source before submitting MISTILL jobs on Explorer:  source slurm/site-explorer.sh
#
# Explorer (Northeastern RC), `multigpu` partition: H200 141 GB nodes d[4052-4055], 24 h wall,
# QOS 8 GPUs and 4 jobs per user; driver 570 -> CUDA 12.8 builds (envs/opd is the cu128 vLLM).
# The H200 nodes are off the InfiniBand fabric: NCCL_IB_DISABLE=1 (RC, 2026-09-10). On a 141 GB
# card every DT arm fits on ONE GPU (Qwen3-4B fp32-master training 88 GiB + the online 14B
# teacher 28 GB), so dt_grid.sh requests one H200 per run here.
# The site values (EXPLORER_DURABLE, ...) come from slurm/site.local.sh, which is not in the repository:
# copy slurm/site.example.sh to slurm/site.local.sh and fill it in.
_site_local="$(dirname "${BASH_SOURCE[0]}")/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
: "${EXPLORER_DURABLE:?set EXPLORER_DURABLE in slurm/site.local.sh (see slurm/site.example.sh)}"
export MISTILL_DURABLE=${EXPLORER_DURABLE}
export MISTILL_ROOT=/scratch/$USER/mistill
export MISTILL_SITE=explorer
export MISTILL_PART=multigpu MISTILL_GRES=gpu:h200 MISTILL_EXCLUDE="" MISTILL_CUDA_MODULE=cuda/12.8.0
export NCCL_IB_DISABLE=1
mkdir -p "$MISTILL_ROOT/slurmlogs"
if [ ! -e "$MISTILL_ROOT/repo" ] || [ ! -e "$MISTILL_ROOT/repo/scripts" ]; then
  rm -f "$MISTILL_ROOT/repo"; ln -sfn "$MISTILL_DURABLE/repo" "$MISTILL_ROOT/repo"
fi
