#!/bin/bash
# DT-005 step (resume after the 06:46 pause; attribution resumes per input): EURLEX Stage C, ONLY if EURLEX Stage B met the automatic criteria (>= 45/50 scoreable, >= 20/50 with P2C);
# the audit criterion is the author's and is read separately
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box
D=$HOME/mistill; cd $D/repo
ok=$(python3 -c "
import json; t = json.load(open('$D/artifacts/DT-005/eurlex/EVENTS_b0.json'))['table']
print(int(t['scoreable'] >= 45 and t['inputs_with_P2C'] >= 20), t['scoreable'], t['inputs_with_P2C'])")
echo "gate: $ok"; [ "${ok%% *}" = "1" ] || { echo "EURLEX Stage B did not meet the automatic criteria; Stage C not run"; exit 3; }
KI_LIMIT=40 TASK=eurlex RTAG=b0 ATAG=b1 DATA_ROOT=$D/data/eurlex57k/screen bash scripts/dt005/dt005_stagec.sbatch
