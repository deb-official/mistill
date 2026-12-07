#!/bin/bash
# DT-005 step (additional test): programming events at the TRACE site (first qualified mention in the reasoning, the clinical site) --
# coverage + M1 for the teacher (reference), the untrained Qwen3-4B and SmolLM3-3B on b0's teacher traces
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0
D=$HOME/mistill; A=$D/artifacts/DT-005/bigcodebench; B=$D/data/bigcodebench/screen/b0; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $A/TR-b0/PACK.json || exit 2
python scripts/dt005/screen_events.py --task bigcodebench_t --data $B --run $A/TR-b0 --model $D/models/Qwen3-14B --out $A/EVENTS_b0_tracesite.json | head -20
for S in Qwen3-14B Qwen3-4B SmolLM3-3B; do MODE=$([ "$S" = SmolLM3-3B ] && echo token || echo char)
  PYTHONPATH=$PWD/scripts/dt005/hf_nocudnn python scripts/eval_mechanism.py --task bigcodebench_t --model $D/models/$S --data $B --traces $A/TR-b0 --split dev --out $A/M1T-$S-b0 --event-mode $MODE
done
python3 - <<'PY'
import json
for s in ("Qwen3-14B", "Qwen3-4B", "SmolLM3-3B"):
    j = json.load(open(f"/home/ubuntu/mistill/artifacts/DT-005/bigcodebench/M1T-{s}-b0/mechanism.json"))
    print(s, {k: (j[k]["n_events"], round(j[k]["frac_positive"], 3), round(j[k]["median_margin"], 2)) for k in j if isinstance(j[k], dict) and j[k].get("n_events")})
PY
