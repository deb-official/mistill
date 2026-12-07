#!/usr/bin/env python3
"""Counts only -- never a pass / fail value: per batch, how many of the manifest's tasks have a TERMINAL sandbox outcome in a run's
GEN-<batch> records (gold.status and gold.passed, the rule of pilot_compare.py Amendment 1), how many are pending, how many have no record.
  terminal_counts.py <eval run dir> <bigcodebench data dir>"""
import json, sys
from pathlib import Path

E, D = Path(sys.argv[1]), Path(sys.argv[2]); total = done = 0
for bt in ("b0", "b1", "b2"):
    man = [json.loads(l) for l in (D / "screen" / bt / "manifest.jsonl").read_text().splitlines() if l.strip()]
    term = pend = miss = 0
    for m in man:
        f = E / f"GEN-{bt}" / "examples" / m["example_id"] / "record.json"
        if not f.exists():
            miss += 1; continue
        g = json.loads(f.read_text()).get("gold") or {}
        if "status" in g and "passed" in g:
            term += 1
        else:
            pend += 1
    total += len(man); done += term
    print(f"{E.name} GEN-{bt}: terminal {term} / {len(man)}; pending {pend}; no record {miss}")
print(f"{E.name}: {'COMPLETE' if done == total else 'INCOMPLETE'} {done} / {total}")
