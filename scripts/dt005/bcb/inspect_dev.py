#!/usr/bin/env python3
"""DT-005 Stage A (programming): print the first ten tasks of the frozen dev order -- the docstring's first lines, the required
libs, and the canonical solution's module-qualified calls (from call_coverage_canonical.json) -- for the qualitative note on
what API-selection decisions look like. Static; nothing is executed."""
import json, sys
import pandas as pd
D = sys.argv[1]
df = pd.read_parquet(f"{D}/raw/v0.1.4.parquet").set_index("task_id")
split = json.load(open(f"{D}/split_v1/split.json")); cov = json.load(open(f"{D}/call_coverage_canonical.json"))["per_task"]
for t in split["dev_order"][:10]:
    r = df.loc[t]; d = json.loads(r["doc_struct"])
    print(f"=== {t}  libs={r['libs']}  reqs={d.get('reqs')}")
    print("   ", " ".join(d.get("description", []))[:420])
    c = cov[t]
    print("    qualified:", c.get("qualified"), "| from-imports:", c.get("from_imports"), "| method calls:", c.get("method_calls", 0))
