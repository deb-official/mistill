#!/bin/bash
# DT-005 step (box4, additional test 2026-10-27; moved here from box3 at 06:24 to run beside the teacher): the untrained Qwen3-1.7B -- a
# weaker same-family student -- at programming's TRACE-site events (bigcodebench_tci): M1 on b0 / b1, then its OWN heads: attribution on
# b0's teacher traces, ranked on trace-site events of the inputs that carry a NULL baseline (null_view.py; see box4 step 03), knock-in /
# necessity at trace-site events on the disjoint b1 (all 80), the reader.
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=Qwen3-1.7B
D=$HOME/mistill; A=$D/artifacts/DT-005/bigcodebench; O=$D/artifacts/DT-005/bigcodebench_tci; SM=$D/models/$S; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn; MODE=char; mkdir -p $O
test -s $SM/config.json -a -s $A/TR-b0/PACK.json -a -s $A/TR-b1/PACK.json || { echo "inputs not staged"; exit 2; }
echo "[$(date -Is)] dt005 tci headroom $S on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for B in b0 b1; do [ -f $O/M1-$S-$B/mechanism.json ] || PYTHONPATH=$HFPP python scripts/eval_mechanism.py --task bigcodebench_tci --model $SM --data $D/data/bigcodebench/screen/$B --traces $A/TR-$B --split dev --out $O/M1-$S-$B --event-mode $MODE; done
HR=$O/HD-S-$S-rank-b0; HA=$O/HD-S-$S-assess-b1
PYTHONPATH=$HFPP python scripts/attribute_heads.py --task bigcodebench_tci --model $SM --data $D/data/bigcodebench/screen/b0 --run-dir $A/TR-b0 --out $HR --mode full --yarn-factor 1.0 --split dev --event-mode $MODE; echo "attribution rc=$?"
V=$HOME/nullview/$(basename $HR); python scripts/dt005/null_view.py $HR $V
python scripts/read_attribution.py --contrast --run-dir $V --out $HR/head_sets_contrast_trace.json --site trace > $HR/CONTRAST_trace.log 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration\|notes" $HR/CONTRAST_trace.log | head -10
PYTHONPATH=$HFPP python scripts/knockin_bins.py --task bigcodebench_tci --model $SM --data $D/data/bigcodebench/screen/b1 --run-dir $A/TR-b1 --out $HA --sets $HR/head_sets_contrast_trace.json --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site trace --event-mode $MODE; echo "knockin rc=$?"
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $HA --kind $K --out $O/CAUSAL-S-$S-b1_$K; done
python3 - "$O" "$S" <<'PY'
import json, sys
o, s = sys.argv[1:]
for b in ("b0", "b1"):
    try:
        j = json.load(open(f"{o}/M1-{s}-{b}/mechanism.json"))
        print(f"M1 {s} {b}", {k: (j[k]["n_events"], round(j[k]["frac_positive"], 3), round(j[k]["median_margin"], 2)) for k in j if isinstance(j[k], dict) and j[k].get("n_events")})
    except Exception as e:
        print(f"M1 {s} {b} missing", e)
PY
echo "[$(date -Is)] DT005_TCI_DONE $S"
