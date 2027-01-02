#!/bin/bash
# DT-014 (PLAN/DT-014-R2-RUNS.md §5): the track's own durable tree on AICR scratch. Inputs are SYMLINKS to the shared,
# read-only artifacts (never written); every DT-014 output is a real directory inside this tree. Idempotent.
#
#   bash scripts/dt014/aicr_tree.sh            # (in an srun -p cpu allocation)
#
# Layout:  $T/tree  = MISTILL_DURABLE (envs, models, hf_home -> /work; data/mimic4/* -> /work + the B validation halves;
#                     artifacts/ with input links + DT-014 outputs)
#          $T/root  = MISTILL_ROOT (repo -> $T/code, slurmlogs/)
set -euo pipefail
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
T=/scratch/$USER/dt014
W=${MISTILL_DURABLE:-${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}}
WA=$W/artifacts
BOXA=/scratch/$USER/dt012_pull/boxA/tree/artifacts        # fp32 SmolLM3 lambda grid (Box A pull, sha-verified 2026-12-17)
D=$T/tree; A=$D/artifacts
mkdir -p "$D" "$A"/DT-000/{runs,eval} "$A"/DT-001/{runs,eval} "$D/data/mimic4" "$T/root/slurmlogs"
ln -sfn "$T/code" "$T/root/repo"
for x in envs models hf_home; do ln -sfn "$W/$x" "$D/$x"; done
for x in "$W"/data/*; do [ "$(basename "$x")" = mimic4 ] || ln -sfn "$x" "$D/data/$(basename "$x")"; done
for x in "$W"/data/mimic4/*; do ln -sfn "$x" "$D/data/mimic4/$(basename "$x")"; done
lnk () {  # lnk <target> <link>: the target must exist
  [ -e "$1" ] || { echo "MISSING $1"; exit 1; }
  ln -sfn "$1" "$2"
}
# ---- shared inputs
lnk "$WA/DT-000/targets_dtk" "$A/DT-000/targets_dtk"
lnk "$WA/DT-000/las_sim" "$A/DT-000/las_sim"
lnk "$WA/DT-001/targets_mech_dtk" "$A/DT-001/targets_mech_dtk"
for x in TR-007 TR-008 HD-S-SmolLM3-3B HD-S-Qwen3-4B; do lnk "$WA/$x" "$A/$x"; done
# ---- A references: bf16 MISTILL s0-s2, bf16 CoT-KD s0-s2 (both students); SmolLM3 PC-T (legacy key, current code)
for st in SmolLM3-3B Qwen3-4B; do
  for s in 0 1 2; do
    for arm in mech vanilla_bf16; do
      r=${st}__${arm}__s$s
      lnk "$WA/M6-$r" "$A/M6-$r"; lnk "$WA/HD-S-$r" "$A/HD-S-$r"; lnk "$WA/DT-001/eval/$r" "$A/DT-001/eval/$r"
    done
  done
done
r=SmolLM3-3B__mech_pctrain_t1__s0
lnk "$WA/M6-$r" "$A/M6-$r"; [ -e "$WA/DT-001/eval/$r" ] && lnk "$WA/DT-001/eval/$r" "$A/DT-001/eval/$r"
# ---- D references (Qwen3-4B): fp32 CoT-KD s0-s2, fp32 MISTILL at its pick lambda 0.01 s0-s2 (bf16 ones are linked above)
for s in 0 1 2; do for arm in vanilla mech_fp32_l0.01; do r=Qwen3-4B__${arm}__s$s; lnk "$WA/M6-$r" "$A/M6-$r"; done; done
[ -e "$WA/M6-Qwen3-4B__base" ] && lnk "$WA/M6-Qwen3-4B__base" "$A/M6-Qwen3-4B__base"
# ---- B: fp32 lambda grid seed 0 (checkpoints on scratch, evals / chains on /work), fp32 CoT-KD s0 (DT-000)
for l in 0.001 0.003 0.01 0.03 0.1; do
  r=SmolLM3-3B__mech_fp32_l${l}__s0
  lnk "$BOXA/DT-001/runs/$r" "$A/DT-001/runs/$r"
  lnk "$WA/DT-001/eval/$r" "$A/DT-001/eval/${r}_val"        # the grid's VAL evaluation (EVAL=val), renamed so no reader takes it for a test cell
  [ -e "$WA/DT-001/eval/${r}_test" ] && lnk "$WA/DT-001/eval/${r}_test" "$A/DT-001/eval/${r}_test"
  [ -e "$WA/HD-S-$r" ] && lnk "$WA/HD-S-$r" "$A/HD-S-$r"
  [ -e "$WA/M6-$r" ] && lnk "$WA/M6-$r" "$A/M6-$r"
done
r=SmolLM3-3B__vanilla__s0
lnk "$WA/DT-000/runs/$r" "$A/DT-000/runs/$r"; lnk "$WA/DT-000/eval/$r" "$A/DT-000/eval/$r"
lnk "$WA/HD-S-$r" "$A/HD-S-$r"; lnk "$WA/M6-$r" "$A/M6-$r"
lnk "$WA/M6-SmolLM3-3B__base" "$A/M6-SmolLM3-3B__base" 2>/dev/null || echo "note: no M6-SmolLM3-3B__base"
# ---- B: the validation halves (PLAN §B.2): V1 = mimic_NNN with NNN even (ranking), V2 = odd (read); both versions
# (_full / _nodx) of a note stay in one half. Data dirs hold symlinks to the per-example dirs + the top-level files.
SRC=$W/data/mimic4/tr006k
for h in V1 V2; do
  O=$D/data/mimic4/tr006k_$h; rm -rf "$O"; mkdir -p "$O"
  for x in "$SRC"/*; do b=$(basename "$x"); [ -d "$x" ] || [ "$b" = manifest.jsonl ] || ln -sfn "$x" "$O/$b"; done
  "$W/envs/mistill/bin/python" - "$SRC" "$O" "$h" <<'EOF'
import json, re, sys
from pathlib import Path
src, out, half = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = [json.loads(l) for l in (src / "manifest.jsonl").read_text().splitlines() if l.strip()]
keep = []
for r in rows:
    n = int(re.fullmatch(r"mimic_(\d+)_(full|nodx)", r["example_id"]).group(1))
    if (n % 2 == 0) == (half == "V1"):
        keep.append(r)
        (out / r["example_id"]).symlink_to(src / r["example_id"])
(out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
print(f"{half}: {len(keep)} examples, {len({r['example_id'][:10] for r in keep})} notes")
EOF
done
echo "TREE_OK $(find "$A" -maxdepth 3 -type l | wc -l) links; broken: $(find "$A" "$D/data" -maxdepth 3 -xtype l | wc -l)"
