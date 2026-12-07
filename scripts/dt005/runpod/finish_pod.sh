#!/bin/bash
# finish_pod.sh ROLE RUN TWIN LABEL -- laptop: close one DT-005 pilot pod after its run's evaluation. (1) The pod's output check
# (check_eval.sh), including stage counts equal to Explorer's; (2) Explorer: move any existing runs/<RUN> aside to
# runs/_superseded/<RUN>.explorer_<stamp>; (3) pull runs/<RUN> + eval/<RUN> to Explorer (dt005_pull_pod.sh on xfer: a digest over every
# file equal on both sides); (4) cancel the held Explorer twin; (5) the pod's logs -> runs/_podlogs/ (not read); (6) sandbox
# (pilot_sandbox.sh -> AICR). Stops at the first failed step. The xfer ssh keeps alive (2026-10-28: a 13-min pull with no output and
# no keepalive left the ssh waiting forever after the remote side had finished). Terminating the pod is left to the operator, after reading this output.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); ROLE=$1 RUN=$2 TWIN=$3 LABEL=$4; R=$HOME/research/code/mistill
read -r _ PODID IP PORT < <(grep "^$ROLE " "$S/hosts") || { echo "no pod $ROLE"; exit 2; }
XF="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 -o ServerAliveCountMax=20 ${EXPLORER_XFER}"; P=${EXPLORER_DURABLE}/artifacts/DT-005/pilot
echo "== $(date '+%T') 1. output check on $ROLE ($PODID)"
c=$("$S/pod.sh" "$ROLE" "bash /workspace/check_eval.sh $RUN" < /dev/null); echo "$c"
{ echo "$c" | grep -q CHECKED && ! echo "$c" | grep -q "MISSING\|SHORT\|rc=[1-9]\|[Ff]all"; } || { echo "STOP: output check failed"; exit 1; }
{ echo "$c" | grep -q "100 in scope" && echo "$c" | grep -q "80 manifest notes" && echo "$c" | grep -q "80 dev notes"; } || { echo "STOP: stage counts differ from Explorer's"; exit 1; }
echo "== $(date '+%T') 2. move Explorer's existing runs/$RUN aside"
$XF "cd $P/runs && if [ -e $RUN ]; then mkdir -p _superseded && mv $RUN _superseded/$RUN.explorer_\$(date +%Y%m%dT%H%M) && echo moved; else echo 'none there'; fi" < /dev/null
echo "== $(date '+%T') 3. pull runs/$RUN + eval/$RUN to Explorer"
$XF "bash dt005_pull_pod.sh $ROLE-$RUN $IP $PORT artifacts/DT-005/pilot/runs/$RUN artifacts/DT-005/pilot/eval/$RUN; tail -2 ~/dt005_pull_$ROLE-$RUN.log" < /dev/null
$XF "grep -q 'PULL_OK $ROLE-$RUN' ~/dt005_pull_$ROLE-$RUN.log" < /dev/null || { echo "STOP: pull not verified"; exit 1; }
echo "== $(date '+%T') 4. cancel the held Explorer twin $TWIN"
ssh -o BatchMode=yes -o ConnectTimeout=30 explorer "scancel $TWIN; sleep 3; sacct -n -X -j $TWIN -o JobID,State | head -1" < /dev/null 2>&1 | grep -v "WARNING\|post-quantum\|store now\|upgraded"
echo "== $(date '+%T') 5. pod logs -> runs/_podlogs/$ROLE-$PODID (not read)"
$XF "mkdir -p $P/runs/_podlogs/$ROLE-$PODID && rsync -a --no-owner --no-group -e 'ssh -i \$HOME/.ssh/id_ed25519_pod -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR' root@$IP:/workspace/mistill/logs/ $P/runs/_podlogs/$ROLE-$PODID/ && echo \"\$(ls $P/runs/_podlogs/$ROLE-$PODID | wc -l) log files\"" < /dev/null
echo "== $(date '+%T') 6. sandbox"
(cd "$R" && bash scripts/dt005/pilot_sandbox.sh "$RUN" "$LABEL" 2>&1 | tail -3)
echo "== $(date '+%T') FINISHED $ROLE -- terminate pod $PODID after reading this"
