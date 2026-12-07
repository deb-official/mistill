#!/bin/bash
# DT-010's preparation, on AICR inside `srun -p cpu` (after `source slurm/site-aicr.sh`); read-only except step 4's copy:
#
#   bash scripts/dt010/prep_pc.sh
#
# 1. The stored targets DT-001/targets_mech_dtk: 494 files, 493 *.mech.pt, and `ls | sort | xargs sha256sum | sha256sum`
#    equal to the value DT-009's log recorded on both clusters (2026-11-16 06:41 EST).
# 2. The student head sets (HD-S-SmolLM3-3B/head_sets_contrast.json): sha256 prefix dd4382939121b4b4 (the DT-009 guard's
#    value), and no head_sets_locus.json beside them (MISTILL s0 trained without one).
# 3. Neither positive-control cell has an HD-S, M6, run or evaluation directory yet.
# 4. PC-R's run dir: DT-001/runs/SmolLM3-3B__mech__s0 copied to DT-001/runs/SmolLM3-3B__mech_pcread__s0, then every file's
#    sha256 compared with the nine values below (MISTILL s0's stored run, equal on AICR and Explorer at 2026-11-18 00:14 EST).
# Writes artifacts/DT-010/prep_ok.txt (commit, host, time) only if every check passes; exits 1 otherwise.
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
cd "${MISTILL_ROOT:?}/repo"; A="$MISTILL_DURABLE/artifacts"; S=SmolLM3-3B; fail=0
R="${S}__mech_pcread__s0"; T="${S}__mech_pctrain_t1__s0"
bad () { echo "PREP FAIL: $*"; fail=1; }
TGT_HASH=1e4274be8f013d55038c2b9d9b62c5ff1bb7cb113e7e510078380ae5c830f1af
WANT="fb8c46fec4ac98bc699ee242edc7114ec4041f92c34fab627866589535d57b2c  ./config.json
d3eec944f1ce50645722a1533ae238130d1b3241a12a3584aba3ab3737733566  ./done
3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814  ./final/chat_template.jinja
d107e96e3f4ca9ea7a68fba760cc4b5a6e932b9975a3f0c45db7fa88da0b1273  ./final/config.json
a4a280d929519ad56905a17927e594b6a46f3cdbb9c7e5c9da30e1b11601ce5b  ./final/generation_config.json
f88c10816e9b6a0b65122577532189a9989a1269bf03c261c9b0f3e40fc007c4  ./final/model.safetensors
7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005  ./final/tokenizer.json
6d2332a6530b9e45d3da3535b943e8f63b4585b56182f29da3f60dc3f469a74e  ./final/tokenizer_config.json
b6d79865f3bf0f0aef1f9b12f6a8c67d6512dee80837d6c9e844a3222699dab7  ./metrics.jsonl"
n=$(ls "$A/DT-001/targets_mech_dtk" | wc -l); m=$(ls "$A/DT-001/targets_mech_dtk" | grep -c '\.mech\.pt$')
h=$(cd "$A/DT-001/targets_mech_dtk" && ls | sort | xargs sha256sum | sha256sum | cut -c1-64)
if [ "$n" -eq 494 ] && [ "$m" -eq 493 ] && [ "$h" = "$TGT_HASH" ]; then echo "1. stored targets: $n files, $m targets, hash equal ($h)"; else bad "stored targets: $n files, $m targets, hash $h"; fi
hs=$(sha256sum "$A/HD-S-$S/head_sets_contrast.json" | cut -c1-16)
[ "$hs" = dd4382939121b4b4 ] && echo "2. student head sets: sha256 $hs (equal)" || bad "student head sets: sha256 $hs"
[ -e "$A/HD-S-$S/head_sets_locus.json" ] && bad "HD-S-$S/head_sets_locus.json exists (MISTILL s0 trained without one)"
for c in "$R" "$T"; do for p in "HD-S-$c" "M6-$c" "DT-001/runs/$c" "DT-001/eval/$c"; do [ -e "$A/$p" ] && bad "$p exists already"; done; done
[ "$fail" -eq 0 ] && echo "3. no HD-S, M6, run or evaluation directory of either positive-control cell"
if [ "$fail" -eq 0 ]; then
  cp -a "$A/DT-001/runs/${S}__mech__s0" "$A/DT-001/runs/$R" || bad "the copy of MISTILL s0's run dir failed"
  got=$(cd "$A/DT-001/runs/$R" && find . -type f | LC_ALL=C sort | xargs sha256sum)
  if [ "$got" = "$WANT" ]; then echo "4. PC-R's run dir $R: 9 of 9 files equal to MISTILL s0's stored run (sha256)"; else
    bad "PC-R's copy differs from the expected hashes:"; diff <(echo "$WANT") <(echo "$got"); fi
fi
if [ "$fail" -eq 0 ]; then
  mkdir -p "$A/DT-010"; echo "prep ok $(git rev-parse --short HEAD) $(hostname -s) $(date '+%F %T %Z')" > "$A/DT-010/prep_ok.txt"
  echo "PREP OK: $(cat "$A/DT-010/prep_ok.txt")"
else echo "PREP NOT OK: nothing was written to DT-010/prep_ok.txt"; exit 1; fi
