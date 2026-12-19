#!/bin/bash
# DT-012 Part T (PLAN/DT-012-T.md §4): build one target set, check it, run its divergence guard. Resumable per note.
#   CPU sets (AICR, inside an allocation: srun -p cpu -c 8 --mem 64G --pty bash, never a login node):
#     source slurm/site-aicr.sh && SET=teven bash scripts/dt012/t_build.sh       (also SET=tshuf, SET=tconst)
#   Teacher-pass sets (one GPU each; a box or a cluster GPU job; the rank pass first for tattn):
#     SET=tattn_rank bash scripts/dt012/t_build.sh    then    SET=tattn bash scripts/dt012/t_build.sh    (also SET=tequal)
#   SMOKE=1: two notes into ${SET}_smoke (no finish, no guard) -- the smoke list of PLAN §5.
# NSHARD: parallel shards (CPU sets; default 8). LIMIT_NOTES: notes of the rank pass (default 100, PLAN §1 OPEN 3).
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"; A=$D/artifacts; T=$A/DT-012
PY="$D/envs/mistill/bin/python"; B=scripts/dt012/build_t_targets.py; TP=scripts/dt012/t_teacher_pass.py
RANKED=$A/DT-001/targets_mech_dtk; DATA=$D/data/mimic4/dtk; TR=$A/TR-008; TEACHER=$D/models/Qwen3-14B
SET="${SET:?teven | tshuf | tconst | tattn_rank | tattn | tequal}"; NSHARD="${NSHARD:-8}"; SMOKE="${SMOKE:-}"
mkdir -p "$T"
sfx=""; lim=""; [ -n "$SMOKE" ] && { sfx="_smoke"; lim="--limit 2"; NSHARD=1; }
cpu_set () {  # cpu_set <subcommand> <out> [args...]
  local sub=$1 out=$2; shift 2
  for i in $(seq 0 $((NSHARD - 1))); do
    $PY $B "$sub" --ranked "$RANKED" --data "$DATA" --traces "$TR" --tokenizer "$TEACHER" --out "$out" --shard "$i/$NSHARD" $lim "$@" \
        > "$T/build_$(basename "$out")_$i.log" 2>&1 &
  done
  wait
  grep -h "shard" "$T"/build_"$(basename "$out")"_*.log | tail -"$NSHARD"
  [ -n "$SMOKE" ] && return 0
  $PY $B finish --ranked "$RANKED" --out "$out"
}
guard () {  # guard <set dir> <variant> <name>
  [ -n "$SMOKE" ] && return 0
  $PY $B guard --ranked "$RANKED" --control "$1" --variant "$2" --out "$T/divergence_$3.json" --require-notes 493
}
splice () {  # splice <dir> <scope>: DT-009's splice of the kept parts (window rows; m and c in the attention scope)
  [ -n "$SMOKE" ] && return 0
  $PY scripts/dt009/splice_kept.py --control "$1" --stored "$RANKED" --scope "$2" --out "${1}_sp"
}
case "$SET" in
  teven) cpu_set even "$T/targets_mech_dtk_teven$sfx" --even-mass "${EVEN_MASS:-per-pool}" --even-window "${EVEN_WINDOW:-even}"
         guard "$T/targets_mech_dtk_teven" even teven ;;
  tshuf) cpu_set shuffle "$T/targets_mech_dtk_tshuf$sfx" --seed "${SHUF_SEED:-0}" --shuffle-m "${SHUF_M:-permute}" \
             --donors "${SHUF_DONORS:-restricted}" --max-drop "${SHUF_MAX_DROP:-0.10}"
         guard "$T/targets_mech_dtk_tshuf" shuffle tshuf ;;
  tconst) cpu_set const "$T/targets_mech_dtk_tconst$sfx"
         guard "$T/targets_mech_dtk_tconst" const tconst ;;
  tattn_rank)
    RLIM="${LIMIT_NOTES:-100}"; [ -n "$SMOKE" ] && RLIM=2
    $PY $TP rank --ranked "$RANKED" --data "$DATA" --traces "$TR" --model "$TEACHER" --layers "${RANK_LAYERS:-all}" \
        --limit-notes "$RLIM" --out "$T/tattn_rank$sfx/part_0of1.json"
    $PY $TP rank-merge --parts "$T/tattn_rank$sfx/part_0of1.json" --out "$T/tattn_ranking$sfx.json" ;;
  tattn|tequal)
    V=${SET#t}; RK=""; [ "$V" = attn ] && RK="--ranking $T/tattn_ranking.json"
    $PY $TP pass --variant "$V" $RK --ranked "$RANKED" --data "$DATA" --traces "$TR" --model "$TEACHER" ${SHARD:+--shard "$SHARD"} $lim \
        --head-sets "$A/HD-002/head_sets_contrast.json" --locus-sets "$A/HD-002/head_sets_locus.json" \
        --out "$T/targets_mech_dtk_$SET$sfx" --out-attn "$T/targets_mech_dtk_${SET}_attn$sfx"
    [ -n "${SHARD:-}" ] && { echo "shard $SHARD done; splice + guard once every shard is"; exit 0; }
    splice "$T/targets_mech_dtk_$SET" full; splice "$T/targets_mech_dtk_${SET}_attn" attn
    guard "$T/targets_mech_dtk_${SET}_sp" "$V" "$SET"; guard "$T/targets_mech_dtk_${SET}_attn_sp" "$V" "${SET}A" ;;
  *) echo "unknown SET $SET"; exit 2 ;;
esac
echo "T_BUILD_DONE $SET$sfx"
