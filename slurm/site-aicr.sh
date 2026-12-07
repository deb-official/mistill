# Source before submitting MISTILL jobs on AICR:  source slurm/site-aicr.sh
#
# AICR differs from Explorer in ways that change how jobs run -- see
# slurm/template.aicr.sbatch for the full list.
# The site values (AICR_DURABLE, ...) come from slurm/site.local.sh, which is not in the repository:
# copy slurm/site.example.sh to slurm/site.local.sh and fill it in.
_site_local="$(dirname "${BASH_SOURCE[0]}")/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
: "${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh (see slurm/site.example.sh)}"
export MISTILL_DURABLE=${AICR_DURABLE}
export MISTILL_ROOT=/scratch/$USER/mistill
export MISTILL_SITE=aicr
export MISTILL_PART=rtx-batch MISTILL_GRES=gpu MISTILL_EXCLUDE=a0009 MISTILL_CUDA_MODULE=cuda/13.1.1   # a0009: cudaErrorDevicesUnavailable on every job 2026-09-14

mkdir -p "$MISTILL_ROOT/slurmlogs"

# The existing sbatch scripts do `cd "$PROJ/repo"`, i.e. $MISTILL_ROOT/repo.
# On AICR the repo lives on durable /work, not on scratch, so link it. Recreated
# on every source because /scratch purges anything older than 30 days.
if [ ! -e "$MISTILL_ROOT/repo" ] || [ ! -e "$MISTILL_ROOT/repo/scripts" ]; then
  rm -f "$MISTILL_ROOT/repo"
  ln -sfn "$MISTILL_DURABLE/repo" "$MISTILL_ROOT/repo"
fi

# Explorer partitions (gpu, gpu-short) do not exist here and sbatch rejects them
# outright -- override per submission, or use slurm/template.aicr.sbatch:
#   Qwen3-14B  -> rtx-batch   (fits: 58.6 GiB peak at 107k tokens on a 95 GiB card)
#   Qwen3-32B  -> b200-batch  (OOMs on RTX at 107k tokens; needs the 178 GiB B200)
export MISTILL_P_14B="--partition=rtx-batch --gres=gpu:1"
export MISTILL_P_32B="--partition=b200-batch --gres=gpu:1"
