# Lambda Cloud GH200 (aarch64). No Slurm: the hd001_* sbatch bodies are plain bash once the
# #SBATCH comment block is ignored, so they run directly. Everything lives under one root
# because the box is ephemeral -- there is no durable/scratch split to respect here.
export MISTILL_DURABLE=/home/ubuntu/mistill
export MISTILL_ROOT=/home/ubuntu/mistill
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$MISTILL_DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$MISTILL_DURABLE/hf_home" "$MISTILL_DURABLE/slurmlogs"
