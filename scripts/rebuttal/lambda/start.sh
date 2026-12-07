#!/bin/bash
# ON THE BOX: start W3.5 on GPUs 0-2 and the two lambda chains sequentially on GPU 3.
D=$HOME/mistill; L=$D/logs; mkdir -p $L
nohup bash $D/run_w35.sh > $L/run_w35.log 2>&1 < /dev/null &
nohup bash -c "bash $D/run_chain.sh Qwen3-4B__mech_fp32_l1__s0 3; bash $D/run_chain.sh Qwen3-4B__mech_fp32_l0.01__s0 3" > $L/run_chains.log 2>&1 < /dev/null &
sleep 2; echo "started: $(pgrep -fc 'run_w35|run_chain') runners"
