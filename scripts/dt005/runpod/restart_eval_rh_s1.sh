# Iceland pod: clear random-head s1's aborted evaluation (ranking traces were missing) and rerun it from scratch
R=Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s1; L=/workspace/mistill/logs
if pgrep -f "[s]cripts/dt005/pilot_eval|[v]llm_generate|[a]ttribute_heads|[k]nockin_bins|[e]val_mechanism" >/dev/null; then echo "STILL RUNNING - not deleting"; exit 1; fi
rm -rf /workspace/mistill/artifacts/DT-005/pilot/eval/Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s1 && echo cleared
echo "EVAL_ABORTED $R (ranking traces missing; TR-b0 + bigcodebench_v2/TR-b2 staged 17:47); outputs cleared $(date -Is)" >> $L/pilot_status
mv $L/pilot_eval_$R.log $L/aborted_eval_rh_s1.log
EVAL_ONLY=$R nohup bash /workspace/run.sh > /dev/null 2>&1 &
echo restarted
