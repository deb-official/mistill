#!/bin/bash
# ON AICR: final pull of every box output dir (additive), verified by containment. v3 (00:40 ET Oct 10): also the
# box's racing duplicate of HD-S lambda 1 (kept as _race_lambda.*, lesson 38) and the box logs; both in the verification.
D=${AICR_DURABLE}; B=ubuntu@${BOX_IP}; K=$HOME/.ssh/id_ed25519_lambda
RSH="ssh -i $K -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -o ConnectTimeout=30"
DIRS=$($RSH $B 'cd /home/ubuntu/mistill/artifacts && ls -d M6own-* REBUTTAL/W3.2/Qwen3-4B__mech_fp32_l0.01__s0 HD-S-Qwen3-4B__mech_randheads_pool0_t1__s1 HD-S-Qwen3-4B__mech_randheads_pool0_t1__s2 M6-Qwen3-4B__mech_randheads_pool0_t1__s1 M6-Qwen3-4B__mech_randheads_pool0_t1__s2 M6-SmolLM3-3B__mech__s2 HD-S-Qwen3-4B__mech_fp32_l0.01__s0 HD-S-SmolLM3-3B__mech__s2 2>/dev/null')
for d in $DIRS; do mkdir -p $D/artifacts/$d; for i in 1 2 3; do rsync -a -r --partial --ignore-existing --exclude='*.tmp' -e "$RSH" $B:/home/ubuntu/mistill/artifacts/$d/ $D/artifacts/$d/ && break; sleep 10; done; done
# extras: box path -> AICR path (relative to $D/artifacts); always refreshed (no --ignore-existing)
EXTRA="HD-S-Qwen3-4B__mech_fp32_l1__s0:_race_lambda.HD-S-Qwen3-4B__mech_fp32_l1__s0 ../logs:REBUTTAL/_lambda_box_20261009/logs"
for m in $EXTRA; do s=${m%%:*}; t=${m#*:}; mkdir -p $D/artifacts/$t; for i in 1 2 3; do rsync -a -r --partial --exclude='*.tmp' -e "$RSH" $B:/home/ubuntu/mistill/artifacts/$s/ $D/artifacts/$t/ && break; sleep 10; done; done
$RSH $B "cd /home/ubuntu/mistill/artifacts && find $(echo $DIRS) -type f -printf '%p %s\n' | sort" > /tmp/lambda_src.txt
(cd $D/artifacts && find $(echo $DIRS) -type f -printf '%p %s\n' 2>/dev/null | sort) > /tmp/lambda_dst.txt
for m in $EXTRA; do s=${m%%:*}; t=${m#*:}
  $RSH $B "cd /home/ubuntu/mistill/artifacts/$s && find . -type f -printf '$t/%P %s\n'" >> /tmp/lambda_src.txt
  (cd $D/artifacts/$t && find . -type f -printf "$t/%P %s\n") >> /tmp/lambda_dst.txt; done
sort -o /tmp/lambda_src.txt /tmp/lambda_src.txt; sort -o /tmp/lambda_dst.txt /tmp/lambda_dst.txt
miss=$(comm -23 /tmp/lambda_src.txt /tmp/lambda_dst.txt | wc -l); n=$(wc -l < /tmp/lambda_src.txt)
if [ "$miss" = 0 ] && [ "$n" -gt 0 ]; then echo "[$(date +%T)] PULL VERIFIED ($n files in $(echo $DIRS | wc -w) dirs + extras)"; echo ok > ~/pull_lambda.done; else echo "[$(date +%T)] PULL MISMATCH $miss of $n"; comm -23 /tmp/lambda_src.txt /tmp/lambda_dst.txt | head -5; echo fail > ~/pull_lambda.done; fi
