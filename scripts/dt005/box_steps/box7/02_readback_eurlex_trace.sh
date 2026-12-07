#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (f) the EURLEX first-mention read-back: the teacher's eurlex_to P2C top-40 (vs P2 top-40, P2C bottom-40, random), b1
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
T=$D/models/Qwen3-14B; HR=$AD/eurlex_to/HD-rank-b0
test -s $HR/head_sets_contrast_trace.json -a -s $AD/eurlex/TR-b1/PACK.json -a -s $D/data/eurlex57k/screen/b1/manifest.jsonl || { echo "not staged"; exit 2; }
echo "[$(date -Is)] readback eurlex_to trace on $(hostname)"
PYTHONPATH=$HFPP python scripts/dt005/screen_readback.py --task eurlex_to --site trace --model $T --data $D/data/eurlex57k/screen/b1 --run-dir $AD/eurlex/TR-b1 --sets $HR/head_sets_contrast_trace.json --out $O/eurlex_to/READBACK_b1; echo "readback eurlex_to trace rc=$?"
echo "READBACK_DONE $(ls $O/eurlex_to/READBACK_b1 2>/dev/null | wc -l) files"
