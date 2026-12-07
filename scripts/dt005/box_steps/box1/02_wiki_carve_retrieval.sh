#!/bin/bash
# DT-005 step: the Wikipedia carve (CPU; test minus inspected ids) then gold-free gte-large retrieval (GPU) on the box
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TOKENIZERS_PARALLELISM=false
D=$HOME/mistill; O=$D/data/wikiseealso/screen_v1; mkdir -p $O; cd $D/repo
if [ ! -s $O/queries_screen_pool.jsonl.gz ]; then
  $D/envs/mistill/bin/python -I scripts/dt005/wiki/build_wiki_screen_sets.py --raw $D/data/wikiseealso/raw/LF-WikiSeeAlso-320K \
    --pilot-manifest $D/data/wikiseealso/pilot_manifest_TR002.jsonl --pilotb $D/data/wikiseealso/pilotB/queries.jsonl.gz --out $O > $O/BUILD.log 2>&1; echo "build rc=$?"
  sha256sum scripts/dt005/wiki/build_wiki_screen_sets.py > $O/SCRIPT.sha256
  (cd $O && sha256sum order.json ret_val.txt screen_pool.txt queries_ret_val.jsonl.gz queries_screen_pool.jsonl.gz labels_trnlead.jsonl.gz leakage.json previously_inspected.json meta.json > SHA256SUMS)
fi
tail -40 $O/BUILD.log
sha256sum scripts/dt005/wiki/wiki_screen_retrieval.py > $O/RETRIEVAL_SCRIPT.sha256
$D/envs/mistill/bin/python -I scripts/dt005/wiki/wiki_screen_retrieval.py --data $O --encoder $D/models/encoders/gte-large; echo "retrieval rc=$?"
