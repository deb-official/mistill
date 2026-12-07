#!/bin/bash
# ON AICR: push the staging list to the Lambda box (relative paths preserved under ~/mistill), then verify by containment.
D=${AICR_DURABLE}; B=ubuntu@${BOX_IP}; K=$HOME/.ssh/id_ed25519_lambda
RSH="ssh -i $K -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15"
cd $D
for i in 1 2 3; do echo "[$(date +%T)] rsync pass $i"; rsync -a -r --partial --files-from=$HOME/lambda_stage_list.txt --relative -e "$RSH" ./ $B:/home/ubuntu/mistill/ && break; sleep 10; done
find $(cat $HOME/lambda_stage_list.txt) -type f -printf "%p %s\n" | sort > /tmp/stage_src.txt
$RSH $B "cd ~/mistill && find $(cat $HOME/lambda_stage_list.txt | tr '\n' ' ') -type f -printf '%p %s\n' | sort" > /tmp/stage_dst.txt
miss=$(comm -23 /tmp/stage_src.txt /tmp/stage_dst.txt | wc -l); n=$(wc -l < /tmp/stage_src.txt)
if [ "$miss" = 0 ]; then echo "[$(date +%T)] STAGED OK ($n files, same sizes)"; echo ok > ~/stage_lambda.done; else echo "[$(date +%T)] MISMATCH $miss of $n"; comm -23 /tmp/stage_src.txt /tmp/stage_dst.txt | head -5; echo fail > ~/stage_lambda.done; fi
