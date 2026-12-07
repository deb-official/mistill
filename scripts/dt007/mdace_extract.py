#!/usr/bin/env python3
"""DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7): extract the MIMIC-III notes MDACE annotates from NOTEEVENTS.csv. Counts and rates only
on stdout; the note text goes to --out, which must be DUA storage (the author's machine, AICR /work).

The CSV is read exactly as MDACE's inject-note-text.py reads it (open(..., "r", encoding="utf8") with the default newline handling,
csv.reader, TEXT = column 10), so MDACE's begin / end offsets index the same strings. Checks, all counted: every MDACE note id is a
ROW_ID; its HADM_ID is the chart's; its CATEGORY / DESCRIPTION match (case and edge whitespace folded); every span satisfies
0 <= begin < end <= len(TEXT); and an offset sanity rate that needs no text on screen -- the share of spans whose both edges sit on
word boundaries at shift 0 against shifts of +-1 / +-2 characters (a misread file would move the peak off 0).

  python3 -I scripts/dt007/mdace_extract.py --noteevents ~/Downloads/mimicdata/mimic3/NOTEEVENTS.csv --mdace <MDACE checkout> --out <dir>
Writes <out>/notes.jsonl (one row per MDACE note id: ROW_ID, SUBJECT_ID, HADM_ID, CHARTDATE, CATEGORY, DESCRIPTION, ISERROR, TEXT) and
<out>/EXTRACT.json (the counts, the MDACE checkout's commit, the sha256 of notes.jsonl and of NOTEEVENTS.csv). Refuses to overwrite.
"""
import argparse, csv, hashlib, json, subprocess, sys
from collections import Counter
from pathlib import Path

COLS = ["ROW_ID", "SUBJECT_ID", "HADM_ID", "CHARTDATE", "CHARTTIME", "STORETIME", "CATEGORY", "DESCRIPTION", "CGID", "ISERROR", "TEXT"]
KEEP = ("ROW_ID", "SUBJECT_ID", "HADM_ID", "CHARTDATE", "CATEGORY", "DESCRIPTION", "ISERROR", "TEXT")
SUBSETS = ("Inpatient/ICD-10/1.0", "Inpatient/ICD-9/1.0", "Profee/ICD-10/1.0", "Profee/ICD-9/1.0")


def fold(s):
    return " ".join(str(s).split()).casefold()


def sha256_file(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def boundary(text, a, b):
    """both edges of [a, b) on word boundaries (alnum inside, non-alnum or the text's edge outside)."""
    if not (0 <= a < b <= len(text)):
        return False
    left = text[a].isalnum() and (a == 0 or not text[a - 1].isalnum())
    right = text[b - 1].isalnum() and (b == len(text) or not text[b].isalnum())
    return left and right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noteevents", required=True); ap.add_argument("--mdace", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "notes.jsonl").exists() or (out / "EXTRACT.json").exists():
        print(f"exists, not overwritten: {out}"); return 1
    mdace = Path(a.mdace)
    want = {}                                                          # note_id -> [(subset, hadm_id, category, description, [(b, e)])]
    for sub in SUBSETS:
        for f in sorted((mdace / "data" / sub).glob("*.json")):
            adm = json.loads(f.read_text())
            for n in adm["notes"]:
                want.setdefault(int(n["note_id"]), []).append((sub, int(adm["hadm_id"]), n["category"], n["description"],
                                                                [(int(x["begin"]), int(x["end"])) for x in n["annotations"]]))
    print(f"MDACE: {len(want)} distinct note ids over {', '.join(SUBSETS)}")
    csv.field_size_limit(sys.maxsize)
    rows, n_read = {}, 0
    with open(a.noteevents, "r", encoding="utf8") as ifp:              # inject-note-text.py's reading, verbatim
        reader = csv.reader(ifp)
        header = next(reader)
        assert [h.strip('"') for h in header] == COLS, f"unexpected header {header}"
        for row in reader:
            n_read += 1
            nid = int(row[0])
            if nid in want:
                rows[nid] = dict(zip(COLS, row))
    print(f"NOTEEVENTS rows read {n_read:,}; MDACE note ids found {len(rows)} / {len(want)}")
    chk = Counter(); shifts = {s: 0 for s in (-2, -1, 0, 1, 2)}; n_spans = 0
    for nid, refs in want.items():
        r = rows.get(nid)
        if r is None:
            chk["note_missing"] += 1; continue
        text = r["TEXT"]
        for sub, hadm, cat, desc, spans in refs:
            chk[f"{sub}|notes"] += 1
            chk[f"{sub}|hadm_equal"] += r["HADM_ID"].strip() != "" and int(float(r["HADM_ID"])) == hadm
            chk[f"{sub}|category_equal"] += fold(r["CATEGORY"]) == fold(cat)
            chk[f"{sub}|description_equal"] += fold(r["DESCRIPTION"]) == fold(desc)
            chk[f"{sub}|iserror"] += r["ISERROR"].strip() == "1"
            for b, e in spans:
                chk[f"{sub}|spans"] += 1; chk[f"{sub}|spans_in_range"] += 0 <= b < e <= len(text)
                if sub == "Inpatient/ICD-10/1.0":
                    n_spans += 1
                    for s in shifts:
                        shifts[s] += boundary(text, b + s, e + s)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "notes.jsonl", "w", encoding="utf8") as f:
        for nid in sorted(rows):
            f.write(json.dumps({k: rows[nid][k] for k in KEEP}, ensure_ascii=False) + "\n")
    commit = subprocess.run(["git", "-C", str(mdace), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"rule": "PLAN/DT-007-EXPLAIN.md §7 (Stage E data)", "mdace_commit": commit, "noteevents_rows": n_read,
           "noteevents_sha256": sha256_file(a.noteevents), "notes_found": len(rows), "notes_wanted": len(want), "checks": dict(sorted(chk.items())),
           "inpatient_icd10_word_boundary_rate_by_shift": {str(s): round(v / max(n_spans, 1), 4) for s, v in shifts.items()},
           "notes_jsonl_sha256": sha256_file(out / "notes.jsonl")}
    (out / "EXTRACT.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
