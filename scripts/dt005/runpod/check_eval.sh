# output check of one pod evaluation, as eval_waiter.sh checks an Explorer one (playbook rule 37), plus stage counts / rc lines only
R=$1; o=/workspace/mistill/artifacts/DT-005/pilot/eval/$R; BS=/workspace/mistill/data/bigcodebench/screen
for x in CAUSAL-b1_P2C.json CAUSAL-b1_P2.json M1-b1/mechanism.json; do [ -s $o/$x ] || echo MISSING_$x; done
for b in b0 b1 b2; do n=$(ls $o/GEN-$b/generations/ 2>/dev/null | grep -c '\.txt$'); N=$(wc -l < $BS/$b/manifest.jsonl); [ $n -ge $N ] && echo "GEN-$b $n/$N" || echo "SHORT_GEN-${b}_$n/$N"; done
grep -aE " in scope |manifest notes, | dev notes, |rc=[0-9]|[Ff]all(ing)? ?back" /workspace/mistill/logs/pilot_eval_$R.log | cut -c1-100
echo "size $(du -sh --apparent-size $o | cut -f1), files $(find $o -type f | wc -l)"; echo CHECKED
