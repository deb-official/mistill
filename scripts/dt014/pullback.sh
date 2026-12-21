#!/bin/bash
# DT-014 pull-back (PLAN/DT-014-R2-RUNS.md §7; lambda-gpu-workflow): one box's outputs to AICR scratch, verified file by file by
# sha256 against the box, then linked into the track's tree. Run INSIDE an AICR cpu job:
#   sbatch -p cpu -c 4 --mem 8G -t 06:00:00 --wrap "bash scripts/dt014/pullback.sh Q|S <ip> [final]"
# Without `final` it pulls what exists (a mid-run snapshot; nothing is linked, no mark). With `final` it requires BOX_DONE in the
# box log, pulls, verifies, links every new top-level output dir into the tree (never over an existing one) and writes
# pull/BACKED_UP_OK_<box> -- the only signal on which the box may be terminated.
set -uo pipefail
BOX="${1:?Q or S}"; H="${2:?ip}"; FINAL="${3:-}"
T=/scratch/saharoy_d_neu/dt014; TA=$T/tree/artifacts; P=$T/pull/$BOX; BR=/home/ubuntu/mistill
KEY=$HOME/.ssh/id_ed25519_lambda; SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30)
E="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
if [ -n "$FINAL" ]; then
  "${SSH[@]}" "ubuntu@$H" "grep -q 'BOX_DONE $BOX' $BR/logs/box_$BOX.log" || { echo "[$(stamp)] NOT_DONE $BOX"; exit 1; }
fi
mkdir -p "$P"
# the staged inputs stay out (they are AICR's own copies); checkpoint.pt never leaves the box
EX=(--exclude 'checkpoint.pt*' --exclude '/artifacts/DT-001/targets_mech_dtk' --exclude '/artifacts/DT-000' --exclude '/artifacts/TR-007'
    --exclude '/artifacts/TR-008' --exclude '/artifacts/HD-S-Qwen3-4B' --exclude '/artifacts/HD-S-SmolLM3-3B'
    --exclude '/artifacts/DT-001/runs/SmolLM3-3B__mech_fp32_l*' --exclude '/artifacts/DT-001/eval/SmolLM3-3B__mech_fp32_l*_val')
for i in 1 2 3; do
  rsync -a --partial --timeout=600 -e "$E" "${EX[@]}" "ubuntu@$H:$BR/artifacts" "ubuntu@$H:$BR/logs" "ubuntu@$H:$BR/slurmlogs" "$P/" && break
  echo "[$(stamp)] rsync attempt $i failed"; [ $i = 3 ] && { echo "[$(stamp)] PULL_FAILED $BOX"; exit 1; }
done
# verify: the same file list and the same sha256 on both sides (logs excepted: a running box still writes them)
"${SSH[@]}" "ubuntu@$H" "cd $BR && find artifacts \( -name 'checkpoint.pt*' -o -path artifacts/DT-001/targets_mech_dtk -o -path artifacts/DT-000 -o -path artifacts/TR-007 \
   -o -path artifacts/TR-008 -o -path artifacts/HD-S-Qwen3-4B -o -path artifacts/HD-S-SmolLM3-3B -o -path 'artifacts/DT-001/runs/SmolLM3-3B__mech_fp32_l*' \
   -o -path 'artifacts/DT-001/eval/SmolLM3-3B__mech_fp32_l*_val' \) -prune -o -type f -print0 | sort -z | xargs -0 sha256sum" > "$P.box.sha256"
(cd "$P" && find artifacts -type f -print0 | sort -z | xargs -0 sha256sum) > "$P.aicr.sha256"
if [ ! -s "$P.box.sha256" ] || ! cmp -s "$P.box.sha256" "$P.aicr.sha256"; then
  echo "[$(stamp)] VERIFY_FAILED $BOX ($(wc -l < "$P.box.sha256") box / $(wc -l < "$P.aicr.sha256") aicr files)"; diff "$P.box.sha256" "$P.aicr.sha256" | head -5; exit 1
fi
echo "[$(stamp)] PULLED $BOX: $(wc -l < "$P.aicr.sha256") files, sha256 identical to the box ($(du -sh "$P/artifacts" | cut -f1))"
[ -n "$FINAL" ] || exit 0
# link new output dirs into the tree: top-level artifacts/<dir> and the per-run dirs under DT-001/{runs,eval} and DT-014 files
cd "$P/artifacts"
for d in */ DT-001/runs/*/ DT-001/eval/*/; do
  d=${d%/}; case "$d" in DT-001|DT-001/runs|DT-001/eval|DT-014) continue ;; esac
  [ -e "$TA/$d" ] || { mkdir -p "$(dirname "$TA/$d")"; ln -s "$P/artifacts/$d" "$TA/$d"; echo "  linked $d"; }
done
mkdir -p "$TA/DT-014/box_$BOX"; cp -n DT-014/* "$TA/DT-014/box_$BOX/" 2>/dev/null
touch "$T/pull/BACKED_UP_OK_$BOX"; echo "[$(stamp)] BACKED_UP_OK $BOX"
