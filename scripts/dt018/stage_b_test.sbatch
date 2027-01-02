#!/bin/bash
#SBATCH --job-name=dt018b-tests
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/dt018/logs/%x.%A.out
#SBATCH --error=/scratch/%u/dt018/logs/%x.%A.err
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
mkdir -p "$R/logs"
cd "$R/repo"
export PYTHONWARNINGS='error,ignore::DeprecationWarning'
export PYTHONPATH="$R/test_deps${PYTHONPATH:+:$PYTHONPATH}"
"$R/tree/envs/mistill/bin/python" -m pytest -q \
  tests/test_dt018_*.py tests/test_dt016_*.py tests/test_dt017_*.py
