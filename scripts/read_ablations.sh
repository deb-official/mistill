#!/bin/bash
# DT-001 §7 (ablations): every ablation cell read on the §6 instruments, for one student -- the tables behind
# walkthrough §5.8 and PLAN §7.2 / §7.4. Run from the repo root, with the artefacts beside the repo (AICR: inside
# `srun -p cpu`, never on a login node):
#   STUDENT=Qwen3-4B   bash scripts/read_ablations.sh      # tiers A–D
#   STUDENT=SmolLM3-3B bash scripts/read_ablations.sh      # tier A′
# ARTIFACTS (default ../artifacts) and ARMS (arm suffixes after "<student>__") override the defaults; arms whose M4
# cell does not exist yet (a seed still training) are skipped.
# Statistics: read_m4.py's tables are MEDIANS over notes of the per-note mean; m4_paired.py prints per-note MEANS beside
# the paired median difference and the two-sided sign test (playbook rule 35).
set -uo pipefail
A=${ARTIFACTS:-../artifacts}; S=${STUDENT:?set STUDENT=Qwen3-4B or SmolLM3-3B}
[ -f .venv/bin/activate ] && source .venv/bin/activate
case $S in
  Qwen3-4B)
    REF="base vanilla__s0 vanilla__s1 vanilla__s2 mech__s0 mech__s1 mech__s2 mech_randheads_t1__s0 mech_randpos_t1__s0"
    ARMS=${ARMS:-"mech_randboth_t1__s0 mech_bottom_t1__s0 mech_p1only_lam0_t1__s0 mech_p2only_lam0_t1__s0 mech_l0.03_0.03__s0 mech_attnonly_t1__s0 mech_interonly_t1__s0 mech_randheads_t1__s1 mech_k8_t1__s0 mech_k100_t1__s0"}
    VS="mech__s0 mech__s1 mech__s2 base"; VS2="mech__s0"
    SECONDARY="P2C:mech_randheads_t1__s1:mech_randheads_t1__s0 P2:mech_randheads_t1__s1:mech_randheads_t1__s0
      P2C:mech__s1:mech__s0 P2:mech__s1:mech__s0 P2C:mech_attnonly_t1__s0:mech_interonly_t1__s0
      P2C:mech_p2only_lam0_t1__s0:mech_p1only_lam0_t1__s0 P2C:mech_randboth_t1__s0:mech_randpos_t1__s0
      P2C:mech_randboth_t1__s0:mech_randheads_t1__s0 P2C:mech_randboth_t1__s0:vanilla__s0 P2C:mech_randboth_t1__s0:vanilla__s1
      P2C:mech_randboth_t1__s0:vanilla__s2 P2C:mech_bottom_t1__s0:mech_randheads_t1__s0 P2:mech_k100_t1__s0:mech__s1
      P2:mech_k100_t1__s0:mech__s2" ;;
  SmolLM3-3B)
    REF="base vanilla__s0 vanilla__s1 feature_kd__s0 mech__s0 mech__s1 mech_randheads_t1__s0 mech_randpos_t1__s0"
    ARMS=${ARMS:-"mech_bottom_t1__s0 mech_bottom_t1__s1 mech_k8_t1__s0"}
    VS="mech__s0 mech__s1 mech_randheads_t1__s0 base vanilla__s0 vanilla__s1"; VS2="mech__s0 mech__s1 mech_randheads_t1__s0"
    SECONDARY="P2C:mech__s1:mech__s0 P2:mech__s1:mech__s0 P2C:vanilla__s1:vanilla__s0 P2:vanilla__s1:vanilla__s0
      P2C:mech_randheads_t1__s0:mech__s0 P2C:mech_randheads_t1__s0:mech__s1 P2C:mech_k8_t1__s0:mech_bottom_t1__s0
      P2:mech_k8_t1__s0:mech_bottom_t1__s0 P2C:mech_bottom_t1__s1:mech_bottom_t1__s0 P2:mech_bottom_t1__s1:mech_bottom_t1__s0
      P2C:mech_k8_t1__s0:mech_bottom_t1__s1 P2C:mech_bottom_t1__s1:mech__s0 P2C:mech_bottom_t1__s1:mech__s1" ;;
  *) echo "unknown STUDENT $S"; exit 1 ;;
esac
cell() { [ -s $A/M6-${S}__$1/faithfulness2.json ]; }
ARMS=$(for a in $ARMS; do cell $a && echo $a; done | tr '\n' ' ')
O=$(for a in $REF $ARMS; do printf "%s__%s," $S $a; done); O=${O%,}
pair() { cell ${2} && cell ${3} && echo "[$1${4:+ ki@$4}] $(python scripts/m4_paired.py --artifacts $A --kind $1 ${4:+--k $4} --pairs ${S}__$2:${S}__$3 | tail -1)"; }   # tag: kind (and bin when not 40)

echo "#### $S — arms read: $ARMS"
echo "#### M4 (medians over notes; read_m4.py --only)"
python scripts/read_m4.py --artifacts $A --prefix M6- --markdown --only --order $O | grep '^|'
echo "#### M2 / M3 (read_mech.py)"
python scripts/read_mech.py --artifacts $A --prefix M6- --markdown --order $O | grep '^|'
echo "#### prefix share at P2C (read_shares.py)"
D=$(for a in base mech__s0 mech_randheads_t1__s0 mech_randpos_t1__s0 $ARMS; do printf "%s/M6-%s__%s " $A $S $a; done)
python scripts/read_shares.py --kind P2C $D | awk '{for(i=1;i<=NF;i++) if($i=="trace_prefix"){print $1, $(i+1)}}'
echo "#### per-note paired P2C (ki@40) against the reference arms (m4_paired.py)"
for a in $ARMS; do for r in $VS; do pair P2C $a $r; done; done
echo "#### per-note paired P2 against $VS2"
for a in $ARMS; do for r in $VS2; do pair P2 $a $r; done; done
echo "#### own top-8 (P2C ki@8) against Mech s0 / s1"
for a in $ARMS; do pair P2C $a mech__s0 8; pair P2C $a mech__s1 8; done
echo "#### secondary pairs"
for x in $SECONDARY; do IFS=: read -r k a b <<< "$x"; pair $k $a $b; done
echo "#### task (read_dt.py --compact; Δ micro-F1 against Mech's seed-averaged notes)"
T=$(mktemp -d); trap 'rm -rf $T' EXIT
for r in base__s0 vanilla__s0 vanilla__s1 vanilla__s2 feature_kd__s0; do
  d=$A/DT-000/eval/${S}__$r; [ -s $d/metrics.json ] && ln -s "$(cd $d && pwd)" $T/; done
for r in mech__s0 mech__s1 mech__s2 vanilla__s1 mech_randheads_t1__s0 mech_randpos_t1__s0 $ARMS; do
  d=$A/DT-001/eval/${S}__$r; [ -s $d/las.json ] && [ -s $d/mechanism.json ] && [ ! -e $T/${S}__$r ] && ln -s "$(cd $d && pwd)" $T/; done
PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference mech --student $S \
  --compact micro_f1,LAS,answer_valid_rate,M1_P1,M1_P2,M1_P2C --order ${S}__base,${S}__vanilla,${S}__mech
echo "#### head overlap and what the base's pools are made of (scripts/head_overlap.py)"
python scripts/head_overlap.py --artifacts $A --student $S $ARMS
