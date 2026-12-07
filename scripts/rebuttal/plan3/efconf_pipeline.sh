#!/bin/bash
# efconf_pipeline.sh -- ON THE LAPTOP (nohup): drive DT-003 A1 Stage 5b on AICR after the lock, stage by stage, through
# scripts/rebuttal/ef_build_cohort.py (which refuses without artifacts/REBUTTAL/A1/LOCK.json): draw (CPU) -> retriever (GPU
# sbatch, RT-003e) -> shortlist (GPU sbatch) -> screen (GPU sbatch, TR-010e; resubmitted until all 300 examples are packed) ->
# cases (CPU: proposals + the authoring export). Each GPU stage is waited on with sacct and verified by its OUTPUTS. Stops on
# the first failure. Prints counts only (never note text). Log ~/lambda_launcher/efconf_pipeline.log.
#   nohup bash scripts/rebuttal/plan3/efconf_pipeline.sh > ~/lambda_launcher/efconf_pipeline.log 2>&1 &
set -u
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes -o ServerAliveInterval=30 aicr-jump"; AREPO=${AICR_DURABLE}/repo
D=${AICR_DURABLE}
PRE="cd $AREPO && source slurm/site-aicr.sh && source \$MISTILL_DURABLE/envs/mistill/bin/activate"
N_NOTES="${N_NOTES:-300}"; SCREEN_MAX_RESUBMIT="${SCREEN_MAX_RESUBMIT:-4}"; POLL="${POLL:-180}"
log() { echo "[$(date '+%F %T')] $*"; }
clean() { grep -v "post-quantum\|store now\|openssh.com/pq\|server may need\|^srun:"; }
die() { log "FAILED: $*"; exit 1; }
wait_job() {  # $1 = job id -> prints the final state
  while :; do
    st=$($AICR "sacct -j $1 -X -n -o State -P 2>/dev/null | head -1" 2>/dev/null | clean | tr -d ' ')
    case "$st" in COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) echo "$st"; return;; esac
    sleep "$POLL"
  done
}
jid_of() { grep -o 'Submitted batch job [0-9]*' | awk '{print $4}' | tail -1; }
log "efconf pipeline started (n_notes $N_NOTES)"

# ---- draw (CPU)
if ! $AICR "test -s $D/data/mimic4/ef_conf_corpus/cohort_draw.json" 2>/dev/null; then
  out=$($AICR "$PRE && srun -p cpu -t 40 -c 4 --mem 48G --job-name efdraw python scripts/rebuttal/ef_build_cohort.py draw 2>&1" 2>&1 | clean)
  echo "$out" | grep -v '^\$ ' | tail -12
  echo "$out" | grep -q "draw OK" || die "draw did not report OK"
fi
log "draw: $($AICR "python3 -c \"import json; d=json.load(open('$D/data/mimic4/ef_conf_corpus/cohort_draw.json')); print(d['n_notes'], 'notes', d['n_subjects'], 'subjects, disjoint', d['disjoint'])\"" 2>/dev/null | clean)"

# ---- retriever (GPU; RT-003e)
if ! $AICR "test -s $D/artifacts/RT-003e/retriever/head.pt" 2>/dev/null; then
  out=$($AICR "$PRE && python scripts/rebuttal/ef_build_cohort.py retriever 2>&1" 2>&1 | clean); j=$(echo "$out" | jid_of)
  [ -n "$j" ] || die "retriever: no job id in: $(echo "$out" | tail -3)"
  log "retriever: RT-003e training job $j submitted; waiting"; st=$(wait_job "$j"); log "retriever job $j $st"
  $AICR "test -s $D/artifacts/RT-003e/retriever/head.pt" 2>/dev/null || die "retriever: RT-003e/retriever/head.pt missing after $st"
fi
log "retriever: RT-003e present ($($AICR "ls $D/artifacts/RT-003e/retriever | tr '\n' ' '; grep -h -o '\"recall[^,}]*' $D/artifacts/RT-003e/bakeoff_dt.json 2>/dev/null | head -2 | tr '\n' ' '" 2>/dev/null | clean))"

# ---- shortlist (GPU)
if ! $AICR "test -s $D/data/mimic4/ef_conf_src/manifest.jsonl" 2>/dev/null; then
  out=$($AICR "$PRE && python scripts/rebuttal/ef_build_cohort.py shortlist 2>&1" 2>&1 | clean); j=$(echo "$out" | jid_of)
  [ -n "$j" ] || die "shortlist: no job id in: $(echo "$out" | tail -3)"
  log "shortlist: job $j submitted; waiting"; st=$(wait_job "$j"); log "shortlist job $j $st"
fi
n=$($AICR "wc -l < $D/data/mimic4/ef_conf_src/manifest.jsonl 2>/dev/null; ls -d $D/data/mimic4/ef_conf_src/efc_* 2>/dev/null | wc -l" 2>/dev/null | clean | tr '\n' ' ')
log "shortlist: manifest rows / prompt dirs = $n"
echo "$n" | awk -v want="$N_NOTES" '{exit !($1==want && $2==want)}' || die "shortlist incomplete ($n, want $N_NOTES)"

# ---- screen (GPU; TR-010e; resumable)
tries=0
while :; do
  done_n=$($AICR "ls $D/artifacts/TR-010e/examples 2>/dev/null | while read e; do [ -s $D/artifacts/TR-010e/examples/\$e/record.json ] && echo x; done | wc -l" 2>/dev/null | clean | tr -d ' ')
  gen_n=$($AICR "ls $D/artifacts/TR-010e/generations 2>/dev/null | wc -l" 2>/dev/null | clean | tr -d ' ')
  log "screen: ${gen_n:-0} generations, ${done_n:-0} packed examples / $N_NOTES"
  [ "${done_n:-0}" -ge "$N_NOTES" ] && break
  [ "$tries" -ge "$SCREEN_MAX_RESUBMIT" ] && die "screen: still incomplete after $tries submissions"
  out=$($AICR "$PRE && python scripts/rebuttal/ef_build_cohort.py screen 2>&1" 2>&1 | clean); j=$(echo "$out" | jid_of)
  [ -n "$j" ] || die "screen: no job id in: $(echo "$out" | tail -3)"
  tries=$((tries+1)); log "screen: TR-010e job $j submitted (submission $tries); waiting"; st=$(wait_job "$j"); log "screen job $j $st"
  echo "$st" | grep -q "FAILED\|OUT_OF_MEMORY\|NODE_FAIL" && die "screen job $j $st (read its log before resubmitting)"
done

# ---- cases (CPU): proposals + authoring export
if ! $AICR "test -s $D/artifacts/REBUTTAL/A1/efconf_prop/cases.jsonl" 2>/dev/null; then
  out=$($AICR "$PRE && srun -p cpu -t 40 -c 4 --mem 32G --job-name efcases python scripts/rebuttal/ef_build_cohort.py cases 2>&1" 2>&1 | clean)
  echo "$out" | grep -E "candidates|cases|excluded|exported|wrote|README|FROZEN|Error|Traceback" | grep -v "^\$ " | cut -c1-220 | tail -14  echo "$out" | grep -q "command failed\|Traceback" && die "cases: the build or the authoring export failed (see above)"
fi
nauth=$($AICR "ls $D/artifacts/REBUTTAL/A1/efconf_prop/authored 2>/dev/null | grep -c '^efc_'" 2>/dev/null | clean | tr -d ' ')
nfinal=$($AICR "python3 -c \"import json; print(json.load(open('$D/artifacts/REBUTTAL/A1/efconf_prop/cohort_row.json'))['final_cases'])\"" 2>/dev/null | clean | tr -d ' ')
[ -n "$nauth" ] && [ "$nauth" = "$nfinal" ] || die "cases: authoring dirs ($nauth) != final_cases ($nfinal) -- the export did not complete"
log "cases: $($AICR "python3 -c \"import json; d=json.load(open('$D/artifacts/REBUTTAL/A1/efconf_prop/cohort_row.json')); print({k:d[k] for k in list(d)[:8]})\"" 2>/dev/null | clean | cut -c1-300); authoring dirs: $($AICR "ls $D/artifacts/REBUTTAL/A1/efconf_prop/authored 2>/dev/null | wc -l" 2>/dev/null | clean | tr -d ' ')"
log "STAGE 5B READY FOR THE AUTHOR: write note_flipped.txt per case under REBUTTAL/A1/efconf_prop/authored/<case>/ (README_AUTHOR.md there), then FROZEN.txt; next: ef_build_cohort.py authored"
log "efconf pipeline finished"
