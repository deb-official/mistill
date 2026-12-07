# Environment for anything that runs vLLM on AICR (envs/opd: trl 1.13 / vllm 0.29 / torch 2.13+cu130).
# FlashInfer JIT-compiles its sampling / attention kernels for sm_120 at first use and needs
# nvcc (the cuda module); the cache lands in ~/.cache/flashinfer. The FlashInfer sampler is
# off: top-k/top-p sampling then runs in torch, no JIT on the sampling path.
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
source "$DURABLE/envs/opd/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
# VLLM_ATTENTION_BACKEND pins NOTHING: vLLM 0.29 ignores it (the B200 smoke 1032375 still selected FLASHINFER). On a
# B200 (sm_100) FLASHINFER's trtllm-gen decode kernel JIT-builds with ninja (absent), vLLM dies at long context and
# eval_student.py falls back to HF generate at ~10x the time (1030824, 2026-09-23). rtx-devel (sm_120) auto-selects
# FLASH_ATTN, so evaluations run there only (PLAN/DT-001 §9). Kept exported for the record of what was tried.
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
# torch.compile / inductor and vLLM caches per job on node-local disk: concurrent jobs sharing
# ~/.cache over NFS hit "[Errno 116] Stale file handle" in inductor's autotuning (job 858543).
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-$$}"
export VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-$$}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
# allocator fragmentation: the colocated GOLD loss failed a 3.9 GiB request with 1.6 GiB free (10405823_1)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
