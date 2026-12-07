#!/bin/bash
# ef_hf_merge_read.sh -- ON THE LAPTOP (nohup): when every shard of the pilot's HF causal half has been pulled to AICR
# (REBUTTAL/A1/<tag>/hf_shards/<arm>/shard<I>/config.json for all arms x shards), merge each arm (ef_merge_shards.py, coverage
# against the frozen ledger) into hf/<arm>/ and run ef_read.sh (behavioural + HF) under srun -p cpu; everything is appended here.
#   TAG=pilot_dev30_au2 PREFIX=ef_pilot30a2 ARMS="teacher Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0" NSHARDS=2 \
#   nohup bash scripts/rebuttal/plan3/ef_hf_merge_read.sh > ~/lambda_launcher/ef_hf_merge_read.log 2>&1 &
set -u
TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"; ARMS="${ARMS:-teacher Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0}"
NSHARDS="${NSHARDS:-2}"; N="${N:-4}"; POLL="${POLL:-600}"; ALLOW_PARTIAL="${ALLOW_PARTIAL:-}"
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo
log() { echo "[$(date '+%F %T')] $*"; }
log "merge-read waiter started: tag $TAG arms [$ARMS] shards $NSHARDS"
while :; do
  have=$($AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts/REBUTTAL/A1/$TAG; n=0; for a in $ARMS; do for i in \$(seq 0 $((NSHARDS-1))); do [ -s \$A/hf_shards/\$a/shard\$i/config.json ] && n=\$((n+1)); done; done; echo \$n" 2>/dev/null | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need" | tail -1)
  need=$(( $(echo $ARMS | wc -w) * NSHARDS ))
  log "shards on AICR: ${have:-?} / $need"
  [ "${have:-0}" -ge "$need" ] && break
  sleep "$POLL"
done
log "=== all shards present; merging + reading on AICR"
$AICR "cd $AREPO && git pull -q --ff-only origin main 2>/dev/null; source slurm/site-aicr.sh && source \$MISTILL_DURABLE/envs/mistill/bin/activate && A=\$MISTILL_DURABLE/artifacts; T=\$A/REBUTTAL/A1/$TAG
for a in $ARMS; do echo \"--- merge \$a\"; srun -p cpu -t 20 -c 2 --mem 8G --job-name efmerge python scripts/rebuttal/plan3/ef_merge_shards.py --tag-dir \$T --arm \$a --n-shards $NSHARDS --cases \$T/cases.jsonl --ledger \$T/approval_ledger.csv --accepted-only --n-samples $N $ALLOW_PARTIAL 2>&1 | grep -v '^srun:' | tail -4; done
echo '=== ef_read (behavioural + HF)'; srun -p cpu -t 30 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX \$T/approval_ledger.csv 2>&1 | grep -v '^srun:' | cut -c1-240
echo '=== push to Explorer'; bash ~/push_explorer_tree.sh artifacts/REBUTTAL/A1/$TAG 2>&1 | grep -E 'VERIFIED|MISMATCH' | tail -1" 2>&1 | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"
log "merge-read waiter finished"
