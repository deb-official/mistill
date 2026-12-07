#!/usr/bin/env python3
"""Host side, static: write the sandbox inputs -- tasks.jsonl (the fields the canonical runner needs) and modules.json (every
dotted name the tasks import or reach through a module-qualified call chain, all prefixes; the image decides which are
modules) -- into a fresh run directory. Nothing is executed."""
import json, sys
from pathlib import Path
import pandas as pd
D, run = Path(sys.argv[1]), Path(sys.argv[2])
run.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(D / "raw" / "v0.1.4.parquet")
with open(run / "tasks.jsonl", "w") as f:
    for r in df.to_dict("records"):
        f.write(json.dumps({k: r[k] for k in ("task_id", "complete_prompt", "canonical_solution", "test", "entry_point")}) + "\n")
cov = json.loads((D / "call_coverage_canonical.json").read_text())["per_task"]
names = set()
for c in cov.values():
    for q in c.get("qualified", {}):
        parts = q.split(".")
        names |= {".".join(parts[:i]) for i in range(1, len(parts))}
    names |= set(c.get("import_aliases", {}).values())
    for full in c.get("from_imports", {}).values():
        parts = full.split(".")
        names |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
(run / "modules.json").write_text(json.dumps(sorted(names)))
print(len(df), "tasks;", len(names), "candidate module names")
