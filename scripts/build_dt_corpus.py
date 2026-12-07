"""Select the distillation corpus (DT-000 §0.4): new MIMIC notes, disjoint from the
characterization set, split into train / test.

Sizes were decided with the user (2026-09-14): 500 train / 150 test. The 100
characterization notes (TR-006, regenerated on the shortlist in HD-002) are the validation
set and never enter training, because the head sets came from them.

Selection reuses build_mimic_trace_set_v2 unchanged: same eligibility filter (test split,
800-2,500 words, 5-25 inventory codes), same four label-count strata, greedy ICD-block
diversity within a stratum, one note per subject; TR-006's notes AND subjects are excluded.
The train/test assignment is stratified on the same strata so the two halves have the same
label-count profile. Only the `nodx` arm (discharge-diagnosis section stripped) is built --
the `full` arm existed to quantify leakage and has done that.

Output (`--out`): `manifest.jsonl` with `split`, `<example_id>/note.txt` (the note only; the
prompt is built later by build_mimic_shortlist_set.py once the retriever is chosen), the
inventory, and `subjects.json` (every subject in this corpus plus TR-006's) for the
retriever's `--exclude-subjects`. CPU-only, deterministic at SEED; the raw CSV never leaves
this machine, and the note text is staged only to DUA-approved storage.
"""
import argparse, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mimic_trace_set_v2 import SEED, block_of, build_inventory, build_pool, select_diverse, strip_dx  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--exclude", required=True, action="append",
                    help="set dir (manifest + inventory) whose notes AND subjects are excluded; repeatable (DT-003 EF-conf: tr006 AND dt)")
    ap.add_argument("--id-prefix", default="dt", help="example-id prefix: dt_<split>_<nnn>_nodx (DT corpus) / efc_... (DT-003 EF-conf)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=150)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    df = pd.read_csv(args.csv)
    df["dx"] = df.icd10_diag.fillna("[]").apply(lambda s: re.findall(r"'([^']+)'", s))
    inventory, desc = build_inventory(df)
    excl = []
    for d in args.exclude:
        old_inv = json.loads((Path(d) / "inventory.json").read_text())
        assert old_inv == [list(x) for x in inventory], f"inventory drifted from {d}"
        excl += [json.loads(l) for l in (Path(d) / "manifest.jsonl").read_text().splitlines()]
    print(f"inventory {len(inventory):,} codes, identical to {', '.join(args.exclude)}; excluding {len(excl)} manifest rows from {len(args.exclude)} set(s)")
    excl_notes = {m["note_id"] for m in excl}
    excl_subjects = set(df[df.note_id.isin(excl_notes)].subject_id) | {int(m["subject_id"]) for m in excl if "subject_id" in m}
    seen_blocks = {b for b in (block_of(c) for m in excl for c in m["gold"]) if b}

    pool = build_pool(df, desc)
    pool["gold"] = pool.dx.apply(lambda cs: [c for c in cs if c in desc])
    avail = pool[~pool.note_id.isin(excl_notes) & ~pool.subject_id.isin(excl_subjects)]
    n = args.n_train + args.n_test
    print(f"pool {len(pool):,} -> {len(avail):,} available ({avail.subject_id.nunique():,} subjects) -> picking {n}")
    picks = select_diverse(avail, n, seen_blocks, rng)
    assert len(picks) == n, f"only {len(picks)} notes available"

    # stratified train/test assignment: within each stratum, a seeded shuffle, then the
    # first share goes to test so both halves keep the label-count profile
    by_stratum = {}
    for r in picks:
        by_stratum.setdefault(int(r["stratum"]), []).append(r)
    test_ids = set()
    for s, rows in sorted(by_stratum.items()):
        rows = sorted(rows, key=lambda r: r["note_id"])
        random.Random(SEED + s).shuffle(rows)
        k = round(len(rows) * args.n_test / n)
        test_ids.update(r["note_id"] for r in rows[:k])
    # exact count: fix rounding drift deterministically
    if len(test_ids) != args.n_test:
        ordered = sorted(picks, key=lambda r: r["note_id"])
        if len(test_ids) < args.n_test:
            for r in ordered:
                if len(test_ids) == args.n_test:
                    break
                test_ids.add(r["note_id"])
        else:
            for r in ordered:
                if len(test_ids) == args.n_test:
                    break
                test_ids.discard(r["note_id"])

    manifest, counters = [], {"train": 0, "test": 0}
    for r in sorted(picks, key=lambda r: r["note_id"]):
        split = "test" if r["note_id"] in test_ids else "train"
        ex_id = f"{args.id_prefix}_{split}_{counters[split]:03d}_nodx"
        counters[split] += 1
        note, removed = strip_dx(str(r["text"]))
        d = out / ex_id
        d.mkdir(exist_ok=True)
        (d / "note.txt").write_text(note)
        manifest.append({"example_id": ex_id, "split": split, "arm": "nodx", "note_id": r["note_id"],
                         "subject_id": int(r["subject_id"]), "gold": r["gold"], "n_gold": len(r["gold"]),
                         "stratum": int(r["stratum"]), "dx_section_removed": bool(removed),
                         "note_chars": len(note),
                         "note_sha256": hashlib.sha256(note.encode()).hexdigest()[:16]})
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
    (out / "inventory.json").write_text(json.dumps(inventory))
    subjects = sorted(set(int(s) for s in excl_subjects) | {m["subject_id"] for m in manifest})
    (out / "subjects.json").write_text(json.dumps(subjects))

    for split in ("train", "test"):
        ms = [m for m in manifest if m["split"] == split]
        if not ms:                                   # --n-train 0 (DT-003 EF-conf): an empty split has no summary
            print(f"  {split}: 0 notes"); continue
        golds = [m["n_gold"] for m in ms]
        strata = Counter(m["stratum"] for m in ms)
        blocks = {b for b in (block_of(c) for m in ms for c in m["gold"]) if b}
        print(f"  {split}: {len(ms)} notes, gold/note {min(golds)}-{max(golds)} (median {sorted(golds)[len(golds) // 2]}), "
              f"strata {dict(sorted(strata.items()))}, ICD blocks {len(blocks)}, "
              f"note chars {min(m['note_chars'] for m in ms):,}-{max(m['note_chars'] for m in ms):,}")
    print(f"wrote {len(manifest)} notes to {out}; {len(subjects)} subjects listed for retriever exclusion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
