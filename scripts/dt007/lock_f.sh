#!/bin/bash
# DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b): write ONE student's lock, $A/DT-007/F/LOCK_<student>.json, before that student's first
# Stage F output -- the sha256 of the whole import path of the pass and the read, and of every input: the MDACE set (manifest, evidence,
# inventory; every prompt.txt and note.txt), Stage E's teacher pack (every trace.txt, gen_meta, PACK_SUMMARY) and its stored teacher
# pass (the validity's source), the student's head-set files (the untrained model's and each arm's own ranking), each arm's training
# config, and each model's config and tokenizer files. Weights are hashed separately ($A/DT-007/F/WEIGHTS_<student>.sha256).
#   source slurm/site-aicr.sh && srun -p cpu -c 4 --mem=8G -t 00:30:00 bash scripts/dt007/lock_f.sh <student>
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; S="$D/data/mimic3/mdace/k"; R="$A/DT-007/F"; T="$A/DT-007/E/teacher/GEN-mdace"; TE="$A/DT-007/E/B2/teacher/mdace"
ST="${1:?student}"; cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
source scripts/dt007/stage_f_arms.sh; f_arms "$ST" || exit 2
umask 077; mkdir -p "$R"; LOCK="$R/LOCK_$ST.json"
[ -e "$LOCK" ] && { echo "[$(date -Is)] exists, never rewritten: $LOCK"; exit 0; }
[ -s "$T/PACK_SUMMARY.json" ] && [ -e "$TE/DONE" ] || { echo "[$(date -Is)] no teacher pack or no Stage E teacher pass: not locking"; exit 2; }
CODE="scripts/dt007/mdace_evidence_heads_x.py scripts/dt007/mdace_evidence_heads.py scripts/dt007/mdace_io.py scripts/dt007/evidence_heads.py scripts/dt007/mdace_read_f.py
scripts/dt007/evidence_heads_read.py scripts/dt007/evidence_heads_b2_read.py scripts/dt007/mdace_f.sbatch scripts/dt007/stage_f_arms.sh scripts/dt007/lock_f.sh
scripts/dt007/read_f.sh scripts/dt007/stage_f_submit.sh scripts/dt007/f_regress.py scripts/dt007/lock.py scripts/attribute_heads.py scripts/train_student.py
scripts/dt005/hf_nocudnn/sitecustomize.py scripts/dt005/codiesp/codiesp_io.py scripts/dt006/codiesp_transfer_read.py scripts/dt006/xtask_read.py
$(ls src/mistill/*.py src/mistill/tasks/*.py)"
IN="$S/manifest.jsonl $S/evidence.json $S/inventory.json $T/PACK_SUMMARY.json $T/gen_meta.jsonl $A/HD-S-$ST/head_sets_contrast.json"
for ex in $(python -c "import json,sys; [print(json.loads(l)['example_id']) for l in open(sys.argv[1])]" "$S/manifest.jsonl"); do
  IN="$IN $S/$ex/prompt.txt $S/$ex/note.txt"; [ -s "$T/examples/$ex/trace.txt" ] && IN="$IN $T/examples/$ex/trace.txt"
done
IN="$IN $(ls $TE/md_*.json $TE/META.json | tr '\n' ' ')"
for arm in $F_ARMS; do
  o=$(f_own_of "$D" "$arm"); [ -s "$o" ] || { echo "[$(date -Is)] missing own head sets for $arm ($o): not locking"; exit 2; }
  m=$(f_model_of "$D" "$arm"); [ -s "$m/config.json" ] || { echo "[$(date -Is)] missing model for $arm ($m): not locking"; exit 2; }
  ls "$m"/*.safetensors > /dev/null 2>&1 || { echo "[$(date -Is)] no weights for $arm ($m): not locking"; exit 2; }
  IN="$IN $o $m/config.json"
  for f in tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do [ -s "$m/$f" ] && IN="$IN $m/$f"; done
  c=$(f_cfg_of "$D" "$arm"); [ -n "$c" ] && IN="$IN $c"
done
python scripts/dt007/lock.py write --out "$LOCK" --repo . --code $CODE --inputs $(echo $IN | tr ' ' '\n' | sort -u | tr '\n' ' ') \
  --rule "PLAN/DT-007-EXPLAIN.md §7b (Stage F, pre-registered 2026-11-11): $ST, arms $F_ARMS"; rc=$?
echo "[$(date -Is)] LOCK_$ST rc=$rc $( [ -s "$LOCK" ] && sha256sum "$LOCK" | cut -c1-16)"; exit $rc
