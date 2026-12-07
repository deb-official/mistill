#!/usr/bin/env python3
"""DT-003 A1 — authored flips, step 1 (memo A1 §1.1a item 6, user's decision 2026-10-16): export every proposed case of a
build for the credentialed author to WRITE the flipped note. Per case, under <out>/<case_id>/ (ENCLAVE: note text; never
printed): note_original.txt (the note body of the `original` condition, verbatim), note_flipped.txt (a copy the author edits
in place into the flipped note: a minimal edit of the evidence sentence(s) toward B), brief.md (A / B codes with their
descriptions, the original with the generator's A-evidence words marked [[..]] for orientation, and the writing rules).
<out>/README_AUTHOR.md states the rules once. stdout: ids and counts only.

  python scripts/rebuttal/ef_author_export.py --cases $D/artifacts/REBUTTAL/A1/pilot_dev30_ex1 --sets $D/data/mimic4 \
      --prefix ef_pilot30x1 --tabular $D/data/icd10cm/icd10cm-tabular-2026.xml
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from icd10cm_tabular import Tabular  # noqa: E402

RULES = """# Writing the flipped note (authored flips; memo A1 §1.1a item 6)

For each case directory: open `note_flipped.txt` (a copy of the original) and edit it IN PLACE so that the note's evidence
supports B instead of A. Rules:
1. Minimal edit: change only the sentence(s) that carry the evidence for A; leave everything else byte-identical (do not
   reflow, re-wrap or fix typos elsewhere).
2. The edited text must support B by the usual clinical reading and no longer support A (rule 2 of the approval rule);
   negation, temporal status, other conditions and numeric / descriptive evidence stay coherent (rule 3).
3. Do not add findings beyond what B needs; do not remove unrelated content.
4. A and B were paired by ICD-10-CM Excludes1 as a proposal aid; whether rule 1 holds (a valid, mutually exclusive pair for
   this note) is your case-level judgement. If the pair is wrong, leave `note_flipped.txt` IDENTICAL to the original and
   record `exclude` + reason code (rule1_pair) in the approval ledger; the proposal keeps its ledger row.
5. Write blind: no confirmatory evaluation output exists for these cases and none is produced before your edits are frozen
   (hashed); the teacher's eligibility-screen traces (TR-010e) exist and are not shown to you during authoring.
6. Nothing from these files leaves the enclave; the ledger carries ids and decisions only.
When done with all cases, say "flips done". The builder derives the evidence spans from your diff, keeps the two automatic
controls and the frozen candidate list, regenerates the approval sheets, and you then record accept / exclude per case.
"""


def mark(note, spans):
    out, last = [], 0
    for a, b in sorted(spans):
        if a < last:
            continue
        out += [note[last:a], "[[", note[a:b], "]]"]; last = b
    out.append(note[last:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="the build dir: cases.jsonl")
    ap.add_argument("--sets", required=True, help="data/mimic4")
    ap.add_argument("--prefix", required=True, help="condition-set prefix (ef_pilot30x1)")
    ap.add_argument("--tabular", default="", help="icd10cm tabular xml for B descriptions outside the inventory")
    ap.add_argument("--out", default="", help="default <cases>/authored")
    args = ap.parse_args()
    cases_dir = Path(args.cases); out = Path(args.out) if args.out else cases_dir / "authored"
    out.mkdir(parents=True, exist_ok=True)
    (out / "README_AUTHOR.md").write_text(RULES)
    tab = Tabular(args.tabular) if args.tabular else None
    inv = {}
    inv_p = Path(args.sets) / f"{args.prefix}_original" / "inventory.json"
    if inv_p.exists():
        inv = {c: d for c, d in json.loads(inv_p.read_text())}
    desc = lambda c: inv.get(c) or (tab.desc(c) if tab else "") or "(description unavailable)"
    n = 0
    for line in (cases_dir / "cases.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        c = json.loads(line); cid = c["case_id"]
        d = Path(args.sets) / f"{args.prefix}_original" / cid
        note = (d / "note.txt").read_text(); sp = json.loads((d / "spans.json").read_text())
        off = sp.get("note_offset", 0)
        ev = [(a - off, b - off) for a, b in sp.get("evidence_a", [])]
        cd = out / cid; cd.mkdir(exist_ok=True)
        (cd / "note_original.txt").write_text(note)
        if not (cd / "note_flipped.txt").exists():                 # never overwrite an edit in progress
            (cd / "note_flipped.txt").write_text(note)
        brief = [f"# {cid}", "", f"A = {c['A']} — {desc(c['A'])}", f"B = {c['B']} — {desc(c['B'])}  (Excludes1 partner; rank {c.get('partner_rank', 0) + 1} of {c.get('n_partners', '?')})",
                 "", "Edit `note_flipped.txt` in place so the evidence supports B instead of A (README_AUTHOR.md). The generator's A-evidence",
                 f"words are marked [[..]] below for orientation only ({len(ev)} spans); your edit is the sentence-level clinical rewrite, not a word swap.",
                 "", "## ORIGINAL (A evidence marked)", "", mark(note, ev), ""]
        (cd / "brief.md").write_text("\n".join(brief))
        n += 1
    print(f"exported {n} cases to {out} (note_original.txt, note_flipped.txt, brief.md each; README_AUTHOR.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
