#!/bin/bash
# DT-006 §6c reads, one axis per call, fixed before any §6c read output (PLAN/DT-006-CODIESP.md §6c, pre-registered 2026-10-31 ≈ 12:30): the
# frozen general reader scripts/dt006/xtask_read.py at k = 40 (the axis's estimand; detected = interval above 0) and k = 8 beside it.
#   AXIS=musique       DT-006/xtask/musique       CAUSAL-assess_P2.json    groups/qwen_bf16.json -> XTASK_musique{,_k8}       (102 inputs)
#   AXIS=bigcodebench  DT-006/xtask/bigcodebench  CAUSAL-assess_P2C.json   groups/qwen_bf16.json -> XTASK_bigcodebench{,_k8}  (80)
#   AXIS=conf_en       DT-006/codiesp/transfer    CAUSAL-conf_en_P2C.json  groups/qwen_bf16.json -> XTASK_conf_en{,_k8}       (100)
#   AXIS=smol_b1       DT-006/codiesp/transfer    CAUSAL-b1_P2C.json       groups/smol.json      -> XTASK_smol_b1{,_k8}       (80)
#   AXIS=smol_conf     DT-006/codiesp/transfer    CAUSAL-conf_P2C.json     groups/smol.json      -> XTASK_smol_conf{,_k8}     (100; the conf replication)
# Guards: every arm the axis ran (Qwen axes: the bf16 six, RandHeads λ 0.3 three, base-4B; SmolLM3: all eight) has its causal file with
# summary.inputs_run = the batch (coverage only; no recovery value is opened before the reader); an existing output is never overwritten.
# The fp32 group of qwen_bf16.json is not run on these axes; the reader reports it as "no complete seed pair".
#   AXIS=musique sbatch -p cpu --gres= -c 2 --mem=8G -t 00:20:00 --export=ALL -J dt006r_mq scripts/dt006/reads_6c_xtask.sh
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; O="$A/DT-006/codiesp"; G=scripts/dt006/groups
AXIS="${AXIS:?musique | bigcodebench | conf_en | smol_b1 | smol_conf}"
QW=""; for s in 0 1 2; do QW="$QW Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s"; done; QW="$QW base-Qwen3-4B"
SM="SmolLM3-3B__mech__s0 SmolLM3-3B__mech__s1 SmolLM3-3B__mech__s2 SmolLM3-3B__vanilla_bf16__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__vanilla__s1 SmolLM3-3B__mech_randheads_t1__s0 base-SmolLM3-3B"
case "$AXIS" in
  musique)      R=$A/DT-006/xtask/musique;      CF=CAUSAL-assess_P2.json;   GF=$G/qwen_bf16.json; ARMS=$QW; N=102; RULE="§6c item 2a: MuSiQue mq_rank, final-site own-heads P2 recovery (the DT-004 estimand)" ;;
  bigcodebench) R=$A/DT-006/xtask/bigcodebench; CF=CAUSAL-assess_P2C.json;  GF=$G/qwen_bf16.json; ARMS=$QW; N=80;  RULE="§6c item 2b: programming b1, trace-site own-heads P2C recovery (the DT-005 estimand)" ;;
  conf_en)      R=$A/DT-006/codiesp/transfer;   CF=CAUSAL-conf_en_P2C.json; GF=$G/qwen_bf16.json; ARMS=$QW; N=100; RULE="§6c item 3: CodiEsp conf_en (the English translation), own-heads P2C recovery" ;;
  smol_b1)      R=$A/DT-006/codiesp/transfer;   CF=CAUSAL-b1_P2C.json;      GF=$G/smol.json;      ARMS=$SM; N=80;  RULE="§6c item 1: SmolLM3-3B clinical students, CodiEsp b1, own-heads P2C recovery" ;;
  smol_conf)    R=$A/DT-006/codiesp/transfer;   CF=CAUSAL-conf_P2C.json;    GF=$G/smol.json;      ARMS=$SM; N=100; RULE="§6c item 1, conf replication: SmolLM3-3B clinical students, CodiEsp conf" ;;
  *) echo "unknown AXIS $AXIS"; exit 2 ;;
esac
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
python - "$R" "$CF" "$N" $ARMS <<'PY' || { echo "inputs incomplete: not reading"; exit 2; }
import json, sys
from pathlib import Path
R, cf, n, arms = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]; bad = []
for a in arms:
    f = R / a / cf
    if not f.exists():
        bad.append(f"missing {a}/{cf}"); continue
    r = json.loads(f.read_text()).get("summary", {}).get("inputs_run")
    if r != n:
        bad.append(f"{a} inputs_run {r}/{n}")
print("\n".join(bad) if bad else f"coverage: {len(arms)} arms, each ran {n} inputs"); sys.exit(1 if bad else 0)
PY
echo "[$(date -Is)] §6c read $AXIS on $(hostname), commit $(git rev-parse --short HEAD)"
rc=0
for k in 40 8; do
  out="$O/XTASK_$AXIS$([ $k = 8 ] && echo _k8)"
  [ -e "$out.json" ] && { echo "exists, not overwritten: $out.json"; continue; }
  python scripts/dt006/xtask_read.py --root "$R" --causal-file "$CF" --k $k --groups "$GF" --out "$out" --rule "$RULE; k = $k" > "$out.log" 2>&1; r=$?; [ $r -ne 0 ] && rc=$r
  echo "[$(date -Is)] XTASK_$AXIS k=$k rc=$r $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
done
echo "[$(date -Is)] DT006_6C_READ_DONE axis=$AXIS rc=$rc"; exit $rc
