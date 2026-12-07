# EF-conf authoring runbook (DT-003 A1, Stage 5b) — for the author

Written 02:17 ET 2026-10-18 after the proposals were built. Rules of the flip itself: `authored/README_AUTHOR.md` (next to the cases).

## Where
AICR `${AICR_DURABLE}/artifacts/REBUTTAL/A1/efconf_prop/authored/<case_id>/`
- `note_original.txt` — the note as the model sees it (do not edit)
- `note_flipped.txt` — starts as a copy; **edit this file in place** (minimal clinical rewrite of the evidence sentence(s) toward B)
- `brief.md` — A and B with their descriptions, the generator's A-evidence words marked `[[..]]` for orientation only
232 case directories, one per patient, in draw order (`efc_test_000…` → `efc_test_299…`; 68 notes had no eligible case).
Nothing from these files leaves the enclave; the assistant sees ids and counts only.

## K = 80 (the user's decisions, 2026-10-18; memo A1 §1b.1: K = 60 at 18:3x ET, raised to 80 at 21:37 ET)
The locked rule yields 232 eligible proposals; the lock planned ≈ 45–50 for ≥ 30 approved. K = 60 was fixed before any case was opened;
after proposals 1–60 were authored (25 edited, 35 unchanged for exclusion) K was raised to 80 before any generation, build or freeze
(adaptive on the author's own yield only; disclosed). The author reviews the **first 80 proposals in the fixed draw order**; proposals
81–232 are **not reached (152)** and are never opened. K counts proposals, not accepted cases: an excluded proposal keeps its place and
is not replaced. Every one of the 80 gets a ledger row and a decision; every exclusion a reason code. Blinding: no confirmatory
evaluation output exists for these cases and none is produced before the freeze; the teacher's eligibility-screen traces (TR-010e)
exist and are not shown to you during authoring.

## Authoring (the first K, in order)
1. Edit `note_flipped.txt` per README_AUTHOR.md. To exclude a case (wrong pair, no coherent flip), leave the file identical to
   the original; you give the reason code in the ledger later.
2. Do not open cases beyond K. Do not change `note_original.txt` or `brief.md`.
3. When finished: say "flips done, K = 80".

## Then (assistant, with you)
4. `bash scripts/rebuttal/plan3/ef_freeze_authored.sh` → `authored/FROZEN.txt` (sha256 of every `note_flipped.txt`) + `FROZEN.meta`.
   After this nothing in `authored/` may change (the build verifies the hashes).
5. `python scripts/rebuttal/ef_build_cohort.py authored --limit-cases 80` → `REBUTTAL/A1/efconf/` : the four condition sets
   `data/mimic4/ef_conf_*`, `approval_sheet/<case_id>.md` (original with your edit marked, the flipped note, the irrelevant and
   order controls), `approval_ledger.csv` (80 rows, one per reviewed proposal: built cases with `decision` blank for you; proposals you left
   unchanged pre-filled `exclude` with `reason_code` blank for you; a missing authored file stops the build as an error).
6. You fill `decision` (accept / exclude) and `reason_code` per row by the four-part rule, reading the sheets; say "ledger done".
   Reason codes (one per excluded row; the pilot used only `other`): `rule1_pair` (A / B not a valid exclusive pair), `rule2_evidence`
   (the edit does not support B or still supports A), `rule3_coherence` (negation / temporal / other conditions broken), `rule4_control`
   (the irrelevant control invalid), `other` (state it in the ledger's date column only if short; otherwise tell the assistant the id).
7. `python scripts/rebuttal/ef_build_cohort.py freeze` → refuses unless every one of the 80 rows has a decision, every exclusion a
   reason code, every accepted case built artifacts, and accepted + excluded = 80 and 80 + not reached = 232; then the ledger is
   frozen by md5 and `cohort_row.json` carries reviewed / built / accepted / excluded / not reached (the §1.1 manifest row); only
   then Stage 6 (behavioural, 14 checkpoints) and Stage 7 (causal) start on the accepted cases.
