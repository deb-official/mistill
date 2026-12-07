#!/bin/bash
# ef_hf_merge_watch_efconf.sh -- ON THE LAPTOP (nohup): Stage 7 close-out of DT-003 A1 on EF-conf. Per arm (teacher 4 shards; bf16 MISTILL
# s0 and bf16 CoT-KD s0, 3 each): when every shard dir <tag>/hf_shards/<arm>/shard<I> exists (the race stopper moves an AICR shard there on
# its done line; a Lambda orchestrator pulls there after .done), run ef_merge_shards.py on AICR (srun cpu; coverage against the frozen ledger,
# accepted cases only, N 4; an unclean merge is removed and retried). When all three arms are merged: ef_read.sh (behavioural + HF half,
# frozen ledger), read_ef_extra.py with --hf (HF G's, backend contrast), the pre-specified SENSITIVITY read over the 29 unflagged cases
# (memo A1 §1b.1: a derived ledger marking positions 21 / 40 / 60 / 71 excluded with reason_code sensitivity_flag), then hf/ + the read files
# pushed to Explorer with count + bytes. Log ~/lambda_launcher/ef_hf_merge_efconf.log.
#   nohup bash scripts/rebuttal/plan3/ef_hf_merge_watch_efconf.sh > ~/lambda_launcher/ef_hf_merge_efconf.log 2>&1 &
set -u
TAG="${TAG:-efconf}"; PREFIX="${PREFIX:-ef_conf}"; POLL="${POLL:-600}"
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo; AR=${AICR_DURABLE}/artifacts
A=$AR/REBUTTAL/A1/$TAG; LEDGER=$A/approval_ledger.frozen-20261018T2224.csv; SENS=$A/approval_ledger.sensitivity29.csv
ARMS="${ARMS:-teacher:4 Qwen3-4B__mech__s0:3 Qwen3-4B__vanilla_bf16__s0:3}"
FLAGGED="${FLAGGED:-efc_test_021_nodx__M19.90__M15.9,efc_test_051_nodx__M43.16__Q76.2,efc_test_075_nodx__I35.1__I06.1,efc_test_091_nodx__F32.9__F33.9}"
PRE="cd $AREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-aicr.sh && source \$MISTILL_DURABLE/envs/mistill/bin/activate"
clean() { grep -v "post-quantum\|store now\|openssh.com/pq\|server may need\|^srun:"; }
log() { echo "[$(date '+%F %T')] $*"; }
merged() { $AICR "test -s $A/hf/$1/config.json" 2>/dev/null; }
all_shards() { $AICR "for i in \$(seq 0 $(( $2 - 1 ))); do test -s $A/hf_shards/$1/shard\$i/config.json || exit 1; done" 2>/dev/null; }
log "merge watcher started: tag $TAG; arms [$ARMS]; sensitivity excludes $(echo $FLAGGED | tr ',' '\n' | wc -l | tr -d ' ') cases"
while :; do
  n=0
  for spec in $ARMS; do arm=${spec%%:*}; k=${spec##*:}
    if merged "$arm"; then n=$((n+1)); continue; fi
    if all_shards "$arm" "$k"; then
      out=$($AICR "$PRE && srun --input=none -p cpu -t 20 -c 4 --mem 16G --job-name efmerge python scripts/rebuttal/plan3/ef_merge_shards.py --tag-dir $A --arm $arm --n-shards $k --cases $A/cases.jsonl --ledger $LEDGER --accepted-only --n-samples 4 2>&1 | tail -4" 2>/dev/null | clean)
      log "$arm: merge -> $(echo "$out" | tr '\n' ' | ' | cut -c1-400)"
      if echo "$out" | grep -q "missing generation files: 0"; then n=$((n+1)); log "$arm: MERGED (coverage complete)"
      else $AICR "rm -rf $A/hf/$arm" 2>/dev/null; log "$arm: merge NOT clean -> hf/$arm removed; retry next poll"; fi
    fi
  done
  log "merged arms: $n / 3"
  [ "$n" -ge 3 ] && break
  sleep "$POLL"
done
log "=== all arms merged; the sensitivity ledger (29 cases) + the reads"
$AICR "$PRE && python - <<PYEOF
import csv
flag = set('$FLAGGED'.split(','))
rows = list(csv.DictReader(open('$LEDGER')))
for r in rows:
    if r['case_id'] in flag and r['decision'].strip().lower() == 'accept':
        r['decision'] = 'exclude'; r['reason_code'] = 'sensitivity_flag'
with open('$SENS', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
acc = sum(1 for r in rows if r['decision'] == 'accept'); print('sensitivity ledger:', acc, 'accepted of', len(rows), '(flagged excluded:', len(flag), ')')
PYEOF" 2>/dev/null | clean
log "--- ef_read.sh (primary read, frozen ledger)"
$AICR "$PRE && srun --input=none -p cpu -t 30 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX $LEDGER 2>&1 | tail -70" 2>/dev/null | clean
log "--- read_ef_extra.py with --hf (HF G's, backend contrast)"
$AICR "$PRE && A=$A; INV=\$MISTILL_DURABLE/data/mimic4/${PREFIX}_original/inventory.json; srun --input=none -p cpu -t 20 -c 4 --mem 16G --job-name efextra python scripts/rebuttal/read_ef_extra.py --cases \$A/cases.jsonl --inventory \$INV --behav teacher=\$A/gen/teacher --behav mistill=\$A/gen/Qwen3-4B__mech__s0 --behav cotkd=\$A/gen/Qwen3-4B__vanilla_bf16__s0 --hf teacher=\$A/hf/teacher --hf mistill=\$A/hf/Qwen3-4B__mech__s0 --hf cotkd=\$A/hf/Qwen3-4B__vanilla_bf16__s0 --pair mistill:cotkd --ledger $LEDGER --accepted-only --out \$A/read_ef_extra_hf.json --md \$A/read_ef_extra_hf.md 2>&1 | grep -E 'G_|L |backend|Backend|ΔD|pair' | head -40" 2>/dev/null | clean
log "--- sensitivity read over the 29 unflagged cases"
$AICR "$PRE && A=$A; INV=\$MISTILL_DURABLE/data/mimic4/${PREFIX}_original/inventory.json; srun --input=none -p cpu -t 20 -c 4 --mem 16G --job-name efsens python scripts/rebuttal/read_ef.py --cases \$A/cases.jsonl --inventory \$INV --behav teacher=\$A/gen/teacher --behav mistill=\$A/gen/Qwen3-4B__mech__s0 --behav cotkd=\$A/gen/Qwen3-4B__vanilla_bf16__s0 --hf teacher=\$A/hf/teacher --hf mistill=\$A/hf/Qwen3-4B__mech__s0 --hf cotkd=\$A/hf/Qwen3-4B__vanilla_bf16__s0 --pair mistill:cotkd --ledger $SENS --accepted-only --out \$A/read_ef.sens29.json --md \$A/read_ef.sens29.md 2>&1 | grep -E 'read_ef —|ΔD|L |target|sham' | head -30" 2>/dev/null | clean
log "--- push hf/ + reads to Explorer"
$AICR "D=${AICR_DURABLE}; X=${EXPLORER_DURABLE}; S=${EXPLORER_XFER}; SSHX=\"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes -o StrictHostKeyChecking=no\"; for sub in hf hf_shards; do \$SSHX \$S \"mkdir -p \$X/artifacts/REBUTTAL/A1/$TAG/\$sub\"; rsync -a -e \"\$SSHX\" \$D/artifacts/REBUTTAL/A1/$TAG/\$sub/ \$S:\$X/artifacts/REBUTTAL/A1/$TAG/\$sub/; echo \"\$sub: here \$(find \$D/artifacts/REBUTTAL/A1/$TAG/\$sub -type f | wc -l) \$(du -sb \$D/artifacts/REBUTTAL/A1/$TAG/\$sub | cut -f1) | explorer \$(\$SSHX \$S \"find \$X/artifacts/REBUTTAL/A1/$TAG/\$sub -type f | wc -l; du -sb \$X/artifacts/REBUTTAL/A1/$TAG/\$sub | cut -f1\" | tr '\n' ' ')\"; done; rsync -a -e \"\$SSHX\" \$D/artifacts/REBUTTAL/A1/$TAG/read_ef*.* \$D/artifacts/REBUTTAL/A1/$TAG/score_behav.json \$D/artifacts/REBUTTAL/A1/$TAG/pooled_pairs*.* \$D/artifacts/REBUTTAL/A1/$TAG/approval_ledger.sensitivity29.csv \$S:\$X/artifacts/REBUTTAL/A1/$TAG/ && echo 'read files pushed'" 2>/dev/null | clean
log "merge watcher finished"
