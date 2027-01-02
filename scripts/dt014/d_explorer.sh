#!/bin/bash
# DT-014 run D on Explorer (PLAN/DT-014-R2-RUNS.md §D.2): the OPD and DistiLLM-2 s0 weights exist only there, so their own-heads
# chains run there (no weights move, no new keys). The track's own tree; inputs are links to the shared project tree.
#
#   bash scripts/dt014/d_explorer.sh setup            # tree + links (login node: links only, no CPU work)
#   bash scripts/dt014/d_explorer.sh smoke            # run A's GPU smoke (a_smoke.sbatch) here when AICR's devel queue is long
#   LOCK=<lock> bash scripts/dt014/d_explorer.sh submit   # one dt001_s6_arm.sbatch per arm, STAGES "hds m4" (Stage 2 only)
set -euo pipefail
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
P=${EXPLORER_DURABLE:?set EXPLORER_DURABLE in slurm/site.local.sh}
T=$P/dt014; D=$T/tree; A=$D/artifacts
case "${1:?setup|submit}" in
setup)
  mkdir -p "$A/DT-000/runs" "$T/root/slurmlogs" "$D/data"
  ln -sfn "$T/code" "$T/root/repo"
  for x in envs models hf_home; do ln -sfn "$P/$x" "$D/$x"; done
  ln -sfn "$P/data/mimic4" "$D/data/mimic4"
  for x in TR-007 TR-008 HD-S-Qwen3-4B; do ln -sfn "$P/artifacts/$x" "$A/$x"; done
  for arm in opd distillm2; do
    r=Qwen3-4B__${arm}__s0
    [ -s "$P/artifacts/DT-000/runs/$r/final/model.safetensors" ] || { echo "MISSING weights $r"; exit 1; }
    ln -sfn "$P/artifacts/DT-000/runs/$r" "$A/DT-000/runs/$r"
  done
  # run A's smoke inputs (training reads them; read-only links)
  mkdir -p "$A/DT-001/runs"
  for x in "$P"/data/*; do [ "$(basename "$x")" = mimic4 ] || ln -sfn "$x" "$D/data/$(basename "$x")"; done
  ln -sfn "$P/artifacts/DT-000/targets_dtk" "$A/DT-000/targets_dtk"
  ln -sfn "$P/artifacts/DT-001/targets_mech_dtk" "$A/DT-001/targets_mech_dtk"
  ln -sfn "$P/artifacts/HD-S-SmolLM3-3B" "$A/HD-S-SmolLM3-3B"
  echo "TREE_OK; broken links: $(find "$A" "$D" -maxdepth 3 -xtype l | wc -l)" ;;
smoke)
  cd "$T/code"
  env MISTILL_DURABLE="$D" MISTILL_ROOT="$T/root" sbatch --export=ALL --partition=gpu --gres=gpu:h200:1 --mem=96G \
    --time=01:30:00 --output="$T/root/slurmlogs/%x.%j.out" scripts/dt014/a_smoke.sbatch ;;
submit)
  : "${LOCK:?}"
  cd "$T/code"
  "$D/envs/mistill/bin/python" scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "LOCK MISMATCH"; exit 3; }
  for arm in opd distillm2; do
    env MISTILL_DURABLE="$D" MISTILL_ROOT="$T/root" ARM="Qwen3-4B__${arm}__s0" STAGES="hds m4" LANES=3 \
      sbatch --export=ALL --job-name="dt014d_$arm" --partition=gpu --gres=gpu:h200:1 --mem=160G --time=08:00:00 slurm/dt001_s6_arm.sbatch
  done ;;
esac
