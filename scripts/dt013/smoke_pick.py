"""DT-013 GPU smoke (PLAN/DT-013-MCD.md §6): choose the smoke notes by file size among the TRAINABLE ones.

The first smoke (job 2206654) ranked every file in DT-000/targets_dtk (639: all splits) and so picked 3 notes that are not
in the 493-note training corpus; train_mcd.py then trained 5 notes and the mech arm none. Here the ranking runs over
load_corpus(split=train) -- optionally only notes with a <id>.mech.pt (events present) and with stage-1 teacher rows.
No file is opened beyond load_corpus's own manifest/record reads; the ids go to --out, the console gets counts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def pick(sizes: dict, eligible, n_long: int = 5, n_med: int = 3) -> tuple[list, list]:
    """(longest, around-median) ids among `eligible`, ranked by `sizes` (bytes, descending; ties by id)."""
    ranked = sorted((i for i in eligible if i in sizes), key=lambda i: (-sizes[i], i))
    longest = ranked[:n_long]
    rest = ranked[n_long:]
    m = len(rest) // 2
    lo = max(0, m - n_med // 2)
    return longest, rest[lo:lo + n_med]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--traces", required=True); ap.add_argument("--targets", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--mech-targets", default="", help="keep only notes with <id>.mech.pt (events present)")
    ap.add_argument("--stage1", default="", help="keep only notes with stage-1 teacher rows")
    ap.add_argument("--n-long", type=int, default=5); ap.add_argument("--n-med", type=int, default=3)
    ap.add_argument("--out", required=True, help="file for the comma-separated ids")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import train_student as TS
    items = TS.load_corpus(a.data, a.traces, a.targets, a.split)
    ok = [it["example_id"] for it in items]
    if a.mech_targets:
        ok = [i for i in ok if (Path(a.mech_targets) / f"{i}.mech.pt").exists()]
    if a.stage1:
        ok = [i for i in ok if (Path(a.stage1) / "teacher_rows" / f"{i}.pt").exists()]
    sizes = {i: (Path(a.targets) / f"{i}.pt").stat().st_size for i in ok}
    longest, med = pick(sizes, ok, a.n_long, a.n_med)
    Path(a.out).write_text(",".join(longest + med))
    print(f"trainable {len(items)}, eligible {len(ok)}, picked {len(longest)} longest + {len(med)} median")
    return 0 if longest else 1


if __name__ == "__main__":
    raise SystemExit(main())
