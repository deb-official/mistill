#!/bin/bash
#SBATCH -p cpu -c 4 --mem=16G -t 01:00:00 -J ef8b_read
#SBATCH -o /scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH -e /scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-006 step 3 Stage 1 -- THE 8B evidence-flip read, frozen 2026-10-30 before any 8B evidence-flip output existed (PLAN/DT-006-EVIDENCE.md
# §3 item 4 (iii)-(iv) and the §5 amendment of 2026-10-30). TAG=efconf8B PREFIX=ef_conf: A1 -- the regime check FIRST (ef8b_regime.py),
# then the primary; TAG=efconfFC8B PREFIX=ef_confFC: A1-FC (its own §1 rules; the primary only, the instrument's validity having been read
# on the teacher in efconfFC). Each tag's cases.jsonl / approval_ledger.csv are byte copies of the locked efconf files (sha256 checked here).
# Guards before anything is read: the locked inputs; exactly the six 8B arms under gen/, each 528 generations + timing.json; each arm's
# test evaluation complete (n 150) with an answer-valid rate >= 0.5 (§3 item 4 (ii): a cell below is excluded BEFORE the EF read -- this job
# then refuses, and the exclusion is made by hand and recorded in §5). The groups are the A1 rule verbatim on the 8B names: primary = bf16
# MISTILL-8B - bf16 CoT-KD-8B over the two seed pairs, delta 0.10, case-clustered bootstrap + exact sign test; MISTILL-8B - RandHeads-8B
# beside it, descriptive (not a test); the control sensitivity without the locked excluded case, as in the 4B reads.
#   source slurm/site-aicr.sh; TAG=efconf8B PREFIX=ef_conf sbatch --export=ALL scripts/dt006/ef8b_read.sbatch
set -euo pipefail
source ${AICR_DURABLE}/repo/slurm/site-aicr.sh
TAG="${TAG:?efconf8B or efconfFC8B}"; PREFIX="${PREFIX:?ef_conf or ef_confFC}"
D="$MISTILL_DURABLE"; A="$D/artifacts/REBUTTAL/A1/$TAG"; E="$D/artifacts/DT-001/eval"
cd "$D/repo"; echo "[$(date -Is)] ef8b_read tag=$TAG prefix=$PREFIX commit $(git rev-parse --short HEAD)"
M0=Qwen3-8B__mech_l0.1__s0; M1=Qwen3-8B__mech_l0.1__s1; C0=Qwen3-8B__vanilla_bf16__s0; C1=Qwen3-8B__vanilla_bf16__s1
R0=Qwen3-8B__mech_randheads_pool0_l0.1__s0; R1=Qwen3-8B__mech_randheads_pool0_l0.1__s1; ARMS="$M0 $M1 $C0 $C1 $R0 $R1"
[ "$(sha256sum < "$A/cases.jsonl" | cut -c1-64)" = e083b24c07f74d3fac666b78eb3fbf41cafd4eade6c2f56e45907ae5d89114e7 ] || { echo "REFUSE: cases.jsonl is not the locked file"; exit 3; }
[ "$(sha256sum < "$A/approval_ledger.csv" | cut -c1-64)" = 64c35a45155d08eb96a7441d882d15e55b511881814c57468953798bd6610a98 ] || { echo "REFUSE: the ledger is not the frozen one"; exit 3; }
[ "$(ls "$A/gen" | sort | tr '\n' ' ')" = "$(printf '%s\n' $ARMS | sort | tr '\n' ' ')" ] || { echo "REFUSE: gen/ holds: $(ls "$A/gen" | tr '\n' ' ')"; exit 3; }
for x in $ARMS; do n=$(find "$A/gen/$x" -name "*.txt" | wc -l); { [ "$n" = 528 ] && [ -s "$A/gen/$x/timing.json" ]; } || { echo "NOT READY: $x $n"; exit 3; }; done
source "$D/envs/mistill/bin/activate"
for x in $ARMS; do
  python - "$E/$x/metrics.json" <<'PY' || { echo "REFUSE: $x has no complete test evaluation with validity >= 0.5"; exit 3; }
import json, sys
m = json.load(open(sys.argv[1])); v = m["answer_valid_rate"]; print(f"  {sys.argv[1].split('/')[-2]}: test n {m['n']}, answer-valid {v:.3f}")
sys.exit(0 if m["n"] == 150 and v >= 0.5 else 1)
PY
done
echo "guards passed: the locked inputs; 6 arms x 528 generations; every arm's test evaluation complete with validity >= 0.5"
bash scripts/rebuttal/plan3/ef_read.sh "$TAG" "$PREFIX" "$A/approval_ledger.csv"
if [ "$TAG" = efconf8B ]; then
  python scripts/dt006/ef8b_regime.py --read "$A/read_ef.json" --cases "$A/cases.jsonl" --ledger "$A/approval_ledger.csv" \
    --group "mistill_8B=$M0,$M1" --group "cotkd_8B=$C0,$C1" --group "randheads_8B=$R0,$R1" --regime-group mistill_8B \
    --out "$A/regime.json" --md "$A/regime.md"
fi
python scripts/rebuttal/ef_pooled_pairs.py --score "$A/score_behav.json" --delta 0.10 \
  --group "primary_bf16_8B=$M0:$C0,$M1:$C1" --group "descriptive_vs_randheads_8B=$M0:$R0,$M1:$R1" \
  --exclude-cases efc_test_070_nodx__N18.3__N19 --out "$A/pooled_pairs.json" --md "$A/pooled_pairs.md"
echo "[$(date -Is)] EF8B_READ_DONE $TAG"
