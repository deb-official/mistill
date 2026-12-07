#!/bin/bash
# DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b): the arms of each 7-8B student, fixed in one place for the lock, the launcher and the read.
# source scripts/dt007/stage_f_arms.sh; f_arms <student>  ->  F_BASE, F_MISTILL / F_COTKD / F_RAND (templates over the seed), F_SEEDS, F_ARMS
f_arms () {
  local s; F_SEEDS="0 1"; F_RAND=""
  case "$1" in
    Qwen3-8B)                     F_MISTILL='Qwen3-8B__mech_l0.1__s{}'; F_RAND='Qwen3-8B__mech_randheads_pool0_l0.1__s{}' ;;   # lambda* 0.1 (Stage 1b-lambda)
    Llama-3.1-8B-Instruct)        F_MISTILL='Llama-3.1-8B-Instruct__mech_l0.03__s{}' ;;                                       # lambda* 0.03 (Stage 1c)
    DeepSeek-R1-Distill-Llama-8B) F_MISTILL='DeepSeek-R1-Distill-Llama-8B__mech_l0.01__s{}' ;;                                # lambda* 0.01 (Stage 1c)
    *) echo "stage_f_arms: unknown student $1" >&2; return 1 ;;
  esac
  F_COTKD="$1__vanilla_bf16__s{}"; F_BASE="base-$1"; F_ARMS="$F_BASE"
  for s in $F_SEEDS; do F_ARMS="$F_ARMS ${F_COTKD//\{\}/$s} ${F_MISTILL//\{\}/$s}"; [ -n "$F_RAND" ] && F_ARMS="$F_ARMS ${F_RAND//\{\}/$s}"; done
  return 0
}
# the student's static YaRN and event mode: Stage 1b's (s8b_ownheads_pair.sbatch) and Stage 1c's (stage1c_cands.sh) own-heads chains
f_flags () { case "$1" in Qwen3-*) F_YF=2.0; F_EM=char ;; Llama-3.1-8B-Instruct|DeepSeek-R1-Distill-Llama-8B) F_YF=1.0; F_EM=token ;; *) return 1 ;; esac; }
f_student_of () { local a="${1#base-}"; echo "${a%%__*}"; }
f_model_of () { case "$2" in base-*) echo "$1/models/${2#base-}" ;; *) local m="$1/artifacts/DT-001/runs/$2/final"; [ -d "$m" ] || m="$1/artifacts/DT-000/runs/$2/final"; echo "$m" ;; esac; }
f_cfg_of () { local c="$1/artifacts/DT-001/runs/$2/config.json"; [ -s "$c" ] || c="$1/artifacts/DT-000/runs/$2/config.json"; [ -s "$c" ] && echo "$c"; }
f_own_of () { case "$2" in base-*) echo "$1/artifacts/HD-S-${2#base-}/head_sets_contrast.json" ;; *) echo "$1/artifacts/HD-S-$2/head_sets_contrast.json" ;; esac; }
