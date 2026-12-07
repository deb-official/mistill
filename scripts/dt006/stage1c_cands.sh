#!/bin/bash
# DT-006 Stage 1c (2026-11-09): the other-family 7-8B candidates and their per-student settings (sourced by the stage1c launchers).
# All three are LlamaForCausalLM: full causal attention, no sliding window, softmax scale head_dim^-1/2 -- the class that
# mistill.attn_capture computes exactly (the paper's SmolLM3-3B path), so no shared code changes. Cross-tokenizer settings are the
# paper's SmolLM3-3B ones (slurm/dt_grid.sh student_flags: THINKING=1, KL_MODE=uld, EVENT_MODE=token). YaRN per mistill.rope:
# <= 1 keeps the released checkpoint's own rope (Llama 3.1: 131,072 native, llama3 scaling); Falcon3's 32,768 window is short of the
# 52k prompt + trace, so static YaRN x2, the mechanism the paper applies to Qwen3-4B. Pre-registration: stamp
# reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json.
s1c_flags () {
  case "$1" in
    Llama-3.1-8B-Instruct|DeepSeek-R1-Distill-Llama-8B) YF=1.0 ;;
    Falcon3-7B-Instruct) YF=2.0 ;;
    *) echo "not a Stage 1c candidate: $1" >&2; return 2 ;;
  esac
  EM=token; KLM=uld; THK=1
}
