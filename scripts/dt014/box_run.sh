#!/bin/bash
# DT-014 (PLAN/DT-014-R2-RUNS.md §7): the whole queue of one Lambda box, after STAGE_OK and its locks.
#   cd ~/mistill/repo && BOX=Q setsid nohup bash scripts/dt014/box_run.sh > ~/mistill/logs/box_Q.log 2>&1 < /dev/null &
# box Q: A Qwen3-4B (corrected), then the Qwen3-4B legacy-key control (amendment 1).
# box S: B's selection steps (hds for 0.01 / 0.03 / 0.1; v1 + v2 for the six arms; valev for CoT-KD s0) -> B_SEL_DONE;
#        A SmolLM3-3B (corrected); then waits for artifacts/DT-014/GO_B_TEST (created only after LOCK_B_READ is written on
#        AICR and committed: §7) and runs B's test step for 0.01 / 0.03 / 0.1.
# Every step is resumable and skips on its own outputs. Last line: BOX_DONE <box> or BOX_FAILED <box> <what>.
set -uo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"; D=$MISTILL_DURABLE; A=$D/artifacts; cd "$MISTILL_ROOT/repo"
BOX="${BOX:?Q or S}"; export LANES=3
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
fail() { echo "[$(stamp)] BOX_FAILED $BOX $*"; exit 1; }
echo "[$(stamp)] box $BOX start; code $(cat SOURCE_REV); $(nvidia-smi --query-gpu=name --format=csv,noheader)"
case "$BOX" in
Q)
  L=$A/DT-014/LOCK_A_Q.json
  LOCK=$L ST=Qwen3-4B KEY=nearmiss STAGE=all bash scripts/dt014/a_cell.sh || fail "A Qwen3-4B"
  LOCK=$L ST=Qwen3-4B CONTROL=1 KEY=legacy STAGE=all bash scripts/dt014/a_cell.sh || fail "control Qwen3-4B" ;;
S)
  LS=$A/DT-014/LOCK_B_SEL.json
  G=SmolLM3-3B__mech_fp32_l; ARMS="${G}0.001__s0 ${G}0.003__s0 ${G}0.01__s0 ${G}0.03__s0 ${G}0.1__s0 SmolLM3-3B__vanilla__s0"
  for l in 0.01 0.03 0.1; do LOCK=$LS ARM=${G}${l}__s0 STEPS="hds" bash scripts/dt014/b_cells.sh || fail "B hds $l"; done
  for arm in $ARMS; do LOCK=$LS ARM=$arm STEPS="v1 v2" bash scripts/dt014/b_cells.sh || fail "B v1/v2 $arm"; done
  LOCK=$LS ARM=SmolLM3-3B__vanilla__s0 STEPS="valev" bash scripts/dt014/b_cells.sh || fail "B valev"
  echo "[$(stamp)] B_SEL_DONE"
  LOCK=$A/DT-014/LOCK_A_S.json ST=SmolLM3-3B KEY=nearmiss STAGE=all bash scripts/dt014/a_cell.sh || fail "A SmolLM3-3B"
  echo "[$(stamp)] A_S_DONE; waiting for GO_B_TEST"
  until [ -f "$A/DT-014/GO_B_TEST" ]; do sleep 60; done
  for l in 0.01 0.03 0.1; do LOCK=$LS ARM=${G}${l}__s0 STEPS="test" bash scripts/dt014/b_cells.sh || fail "B test $l"; done ;;
*) fail "unknown box" ;;
esac
echo "[$(stamp)] BOX_DONE $BOX"
