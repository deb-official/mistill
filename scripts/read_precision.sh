#!/bin/bash
# DT-001 §7.6 (walkthrough §5.9): the precision control — vanilla at Mech's master-weight precision (`--bf16-params`)
# against Mech (bf16) and DT-000's vanilla (fp32), on the task, on the §6 instruments and in the training loss.
# Run from the repo root, with the artefacts beside it (AICR: inside `srun -p cpu`, never on a login node):
#   bash scripts/read_precision.sh            # both students; cells not yet measured are skipped
# Statistics as in read_ablations.sh: read_m4.py tables are MEDIANS over notes; m4_paired.py prints per-note MEANS
# beside the paired median difference and the two-sided sign test; read_dt.py pairs seed-averaged per-note values.
set -uo pipefail
A=${ARTIFACTS:-../artifacts}
[ -f .venv/bin/activate ] && source .venv/bin/activate
cell() { [ -s $A/M6-$1/faithfulness2.json ]; }
pair() { cell ${2} && cell ${3} && echo "[$1] $(python scripts/m4_paired.py --artifacts $A --kind $1 --pairs $2:$3 | tail -1)"; }
for S in Qwen3-4B SmolLM3-3B; do
  case $S in Qwen3-4B) SEEDS="0 1 2" ;; *) SEEDS="0" ;; esac
  echo "######## $S"
  T=$(mktemp -d)
  for r in base__s0 vanilla__s0 vanilla__s1 vanilla__s2 feature_kd__s0 feature_kd__s1 feature_kd__s2; do
    d=$A/DT-000/eval/${S}__$r; [ -s $d/metrics.json ] && ln -s "$(cd $d && pwd)" $T/; done
  for r in vanilla__s1 mech__s0 mech__s1 mech__s2 vanilla_bf16__s0 vanilla_bf16__s1 vanilla_bf16__s2; do
    d=$A/DT-001/eval/${S}__$r; [ -s $d/las.json ] && [ -s $d/mechanism.json ] && [ ! -e $T/${S}__$r ] && ln -s "$(cd $d && pwd)" $T/; done
  echo "#### task — Δ micro-F1 against Mech's seed-averaged notes"
  PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference mech --student $S \
    --compact micro_f1,LAS,answer_valid_rate,M1_P1,M1_P2,M1_P2C --order ${S}__base,${S}__vanilla,${S}__vanilla_bf16,${S}__mech
  echo "#### task — Δ micro-F1 against the fp32 vanilla's seed-averaged notes"
  PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference vanilla --student $S \
    --compact micro_f1,LAS,answer_valid_rate --order ${S}__base,${S}__vanilla,${S}__vanilla_bf16,${S}__mech
  rm -rf $T
  O="${S}__base"; for x in vanilla__s0 vanilla__s1 vanilla__s2 vanilla_bf16__s0 vanilla_bf16__s1 vanilla_bf16__s2 mech__s0 mech__s1 mech__s2; do O="$O,${S}__$x"; done
  echo "#### M4 (medians; read_m4.py --only)"
  python scripts/read_m4.py --artifacts $A --prefix M6- --markdown --only --order $O | grep '^|'
  echo "#### M2 / M3 (read_mech.py)"
  python scripts/read_mech.py --artifacts $A --prefix M6- --markdown --order $O | grep '^|'
  echo "#### Mech − bf16 vanilla and bf16 − fp32 vanilla, seed-matched (P2C, P2)"
  for s in $SEEDS; do for k in P2C P2; do
    pair $k ${S}__mech__s$s ${S}__vanilla_bf16__s$s; pair $k ${S}__vanilla_bf16__s$s ${S}__vanilla__s$s; done; done
  if [ "$S" = Qwen3-4B ]; then
    echo "#### pooled over the three seed pairs (P2C): Mech − bf16 vanilla"
    ok=1; for s in 0 1 2; do cell ${S}__vanilla_bf16__s$s || ok=0; done
    [ $ok = 1 ] && python scripts/m4_paired.py --artifacts $A --kind P2C --pooled \
      --pairs ${S}__mech__s0:${S}__vanilla_bf16__s0,${S}__mech__s1:${S}__vanilla_bf16__s1,${S}__mech__s2:${S}__vanilla_bf16__s2 | tail -2
    echo "#### seed spread of the bf16 vanilla seeds (finding (3) at matched precision)"
    for k in P2C P2; do pair $k ${S}__vanilla_bf16__s1 ${S}__vanilla_bf16__s0; pair $k ${S}__vanilla_bf16__s2 ${S}__vanilla_bf16__s0; pair $k ${S}__vanilla_bf16__s2 ${S}__vanilla_bf16__s1; done
  fi
  echo "#### training loss (metrics.jsonl): CE at steps 5 / 20 / 60 / 120 and the last step"
  for r in vanilla__s0 vanilla__s1 vanilla__s2 vanilla_bf16__s0 vanilla_bf16__s1 vanilla_bf16__s2 mech__s0; do
    for root in DT-000 DT-001; do f=$A/$root/runs/${S}__$r/metrics.jsonl; [ -s $f ] || continue
      python3 - "$f" "${S}__$r" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
tr = [r for r in rows if r.get("ce") is not None]
pick = {r["step"]: r["ce"] for r in tr if r["step"] in (5, 20, 60, 120)}
cfg = json.load(open(sys.argv[1].replace("metrics.jsonl", "config.json")))
print(f"  {sys.argv[2]:34s} bf16_params={cfg.get('bf16_params')!s:5s} " + "  ".join(f"s{k} {v:.3f}" for k, v in sorted(pick.items()))
      + (f"  | last s{tr[-1]['step']} {tr[-1]['ce']:.3f}" if tr else ""))
PY
      break; done; done
done
