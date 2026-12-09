#!/bin/bash
# The paper's numbers pipeline on AICR: runs scripts/paper_numbers.py inside an `srun -p cpu` allocation (never on a login
# node; it starts in seconds and costs no queue position) and writes numbers.json / numbers.tex / tab_*.tex / fig_data.json.
#
#   ssh aicr-jump 'cd ${AICR_DURABLE}/repo && bash scripts/paper_numbers.sh'      # -> ~/paper_numbers_out
#   OUT=<dir> ARTIFACTS=<dir> bash scripts/paper_numbers.sh                                       # overrides
#
# Environment: the cluster env $DURABLE/envs/mistill (numpy + scipy). The repo's .venv on AICR is a copy of the Mac's
# venv (its activate script points at /Users/...), so `source .venv/bin/activate` falls through to /usr/bin/python there.
#
# Then, on the Mac -- the one command that brings the outputs home (tables, macros and the figure data: aggregates only,
# no note text) and draws the two figures (matplotlib is not in the AICR env; any Python with matplotlib will do):
#   rsync -a --include='numbers.tex' --include='tab_*.tex' --include='fig_data.json' --exclude='*' \
#       aicr-jump:paper_numbers_out/ ~/research/drafts/stamp/sections/generated/ && \
#   cd ~/research/code/mistill && for f in ablation curve; do /opt/homebrew/Caskroom/miniconda/base/bin/python \
#       scripts/fig_$f.py --data ~/research/drafts/stamp/sections/generated/fig_data.json \
#       --out ~/research/drafts/stamp/figures/fig_$f.pdf; done
# (numbers.json -- every number with its statistic and source -- and paper_numbers.log stay in ~/paper_numbers_out.)
# The paper \inputs every tab_*.tex (main text: tab_faithfulness_main, tab_main, tab_mech_main = Tables 1-3; the appendix:
# the rest) and, from its main file, numbers.tex; fig_ablation.py / fig_curve.py draw Figures 2, 5 and 6 from fig_data.json into
# stamp/figures/.
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."
OUT=${OUT:-$HOME/paper_numbers_out}
ARTIFACTS=${ARTIFACTS:-../artifacts}
ENV=${MISTILL_ENV:-${AICR_DURABLE}/envs/mistill}
if [ -z "${SLURM_JOB_ID:-}" ]; then
  exec srun -p cpu -t 30 -c 4 --mem 16G --job-name paper_numbers bash "$SELF" "$@"
fi
# shellcheck disable=SC1091
source "$ENV/bin/activate"
echo "paper_numbers: $(hostname), job $SLURM_JOB_ID, python $(command -v python), out $OUT"
PYTHONPATH=src python scripts/paper_numbers.py --artifacts "$ARTIFACTS" --out "$OUT"
