#!/bin/bash
# DT-003 A3: two more seeds of the selected fp32 setting (W1.2's lambda 0.01), identical to seed 0 except the seed.
# Wraps slurm/rebuttal_stage2.sh with the fp32 settings (PLAN/DT-003-TRANSFER-TESTS.md §1.1, §4; memo A3 §2).
#   fp32 master weights peak 97.5 GiB -> B200 only; b200-devel = 4-h tasks, so STOP_AFTER 12000 s and the sbatch's
#   resumable array (1-2%1); a slow-CPU node may need a continuation (resubmit the SAME line: the launcher skips a run
#   only on its `done` marker and the trainer resumes from its checkpoint). The chained test eval runs on rtx-devel
#   (vLLM 0.29 falls back to HF on B200); if an array task fails, Slurm cancels the chained eval -> resubmit it without
#   the dependency, as W1.2 did. Eval dirs: DT-001/eval/Qwen3-4B__mech_fp32_l0.01__s{1,2} (unsuffixed = test, the
#   launcher's naming; seed 0's test eval is the odd `_s0_test` because `_s0` holds its val eval).
#   Usage (AICR):  source slurm/site-aicr.sh && DRY=1 bash scripts/rebuttal/plan3/a3_launch.sh   # print
#                  source slurm/site-aicr.sh && bash scripts/rebuttal/plan3/a3_launch.sh         # submit
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh first}"
FREE_GB=$(df -BG --output=avail "$MISTILL_DURABLE" | tail -1 | tr -dc '0-9')
if [ "${FREE_GB:-0}" -lt 100 ]; then echo "FATAL: only ${FREE_GB} GB free under $MISTILL_DURABLE (each fp32 run keeps a 45 GB transient checkpoint; need >= 100)"; exit 1; fi
echo "free: ${FREE_GB} GB; host $(hostname); $(date)"
cd "$MISTILL_DURABLE/repo"
SEEDS="${SEEDS:-1 2}" ARMS="mech_fp32_l0.01" MODE=full \
P_TRAIN="${P_TRAIN:-b200-devel}" T_TRAIN="${T_TRAIN:-04:00:00}" STOP_AFTER="${STOP_AFTER:-12000}" MEM="${MEM:-184G}" \
P_EVAL="${P_EVAL:-rtx-devel}" T_EVAL="${T_EVAL:-04:00:00}" \
bash slurm/rebuttal_stage2.sh
