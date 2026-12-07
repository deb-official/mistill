#!/bin/bash
#SBATCH --job-name=dt007Eprep
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7 item 2): the MDACE set in the students' format. (1) scripts/dt007/mdace_build.py (skipped when
# src/manifest.jsonl exists: it never overwrites) and (2) the shortlist with the DT corpus's own construction, slurm/build_shortlist.sbatch's
# command with explicit paths (RT-003 retriever, linear+dense, K 1000, completion of the top 200, seed 0) -> $D/data/mimic3/mdace/k.
# Counts only in the log. Data stays go-rwx (DUA storage).
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/mdace_prep.sbatch
set -euo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; M3="$D/data/mimic3"; SRC="$M3/mdace/src"; OUT="$M3/mdace/k"
umask 077; cd "$D/repo"; source "$D/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false
echo "[$(date -Is)] DT-007 E prep on $(hostname) commit $(git rev-parse --short HEAD)"
if [ ! -s "$SRC/manifest.jsonl" ]; then
  python3 -I scripts/dt007/mdace_build.py --notes "$M3/raw/mdace_extract/notes.jsonl" --mdace "$M3/MDACE" --inventory "$D/data/mimic4/dtk/inventory.json" --out "$SRC" \
    | grep -E '"eligible"|_sha256'
fi
[ -s "$OUT/manifest.jsonl" ] && { echo "[$(date -Is)] exists, not rebuilt: $OUT"; exit 0; }
python scripts/build_mimic_shortlist_set.py --src "$SRC" --out "$OUT" --retriever "$A/RT-003/retriever" --arm linear+dense --topk 1000 --complete-top 200 --seed 0
cp "$SRC/evidence.json" "$SRC/BUILD.json" "$OUT/"
python - "$SRC" "$OUT" <<'EOF'
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
NOTE_MARK, n_eq = "\n\nDISCHARGE SUMMARY\n\n", 0
man = [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()]
for m in man:
    p = (out / m["example_id"] / "prompt.txt").read_text(); note = (src / m["example_id"] / "note.txt").read_text()
    d0 = p.index(NOTE_MARK) + len(NOTE_MARK); n_eq += p[d0:d0 + len(note)] == note
print(f"prompts {len(man)}; note verbatim in the prompt {n_eq} / {len(man)}; candidates median {sorted(m['n_candidates'] for m in man)[len(man) // 2]}; "
      f"prompt chars median {sorted(m['prompt_chars'] for m in man)[len(man) // 2]:,}")
EOF
chmod -R go-rwx "$M3"
echo "[$(date -Is)] DT007_EPREP_DONE"
