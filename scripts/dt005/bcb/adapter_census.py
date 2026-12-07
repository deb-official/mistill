#!/usr/bin/env python3
"""Host side, static: the adapter's own census on the canonical programs (each wrapped as the final ```python block of an empty
reasoning) under the image's API inventory -- distinct resolved module calls, P2 events, skipped call classes, bad tokenization
-- i.e. how many API-selection P2 sites the adapter would find if the teacher wrote the reference program. P2C needs the
reasoning, so it is not counted here. Nothing is executed (tokenization + ast only).

  PYTHONPATH=<staged src> python -I adapter_census.py $D/data/bigcodebench $D/models/Qwen3-14B
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from mistill.tasks import bigcodebench as bcb
D, tokdir = Path(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained(tokdir)
inv = bcb.ApiInventory.from_file(D / "api_inventory.json", tok)
df = pd.read_parquet(D / "raw" / "v0.1.4.parquet")
split = json.loads((D / "split_v1" / "split.json").read_text()); dev = set(split["dev_order"])
rows, tot = [], Counter()
for r in df.to_dict("records"):
    code = r["complete_prompt"] + "\n" + r["canonical_solution"]
    trace = "<think>\n\n</think>\n```python\n" + code.rstrip("\n") + "\n```\n"
    ev, s = bcb.extract_events(trace, tok, inv, {"task_id": r["task_id"]})
    p2 = [e for e in ev if e.kind == "P2"]
    rows.append({"task_id": r["task_id"], "dev": r["task_id"] in dev, "distinct_calls": s["distinct_calls"], "P2": len(p2),
                 "P2_k0": sum(e.char_index == 0 for e in p2), "n_comp_median": float(np.median([len(e.competitor_ids) for e in p2])) if p2 else 0,
                 **{k: s[k] for k in ("module_qualified_calls", "repeat_calls", "from_import_name_calls", "from_import_attr_calls", "method_calls",
                                      "class_qualified_calls", "unresolved_module_calls", "unresolved_attr_calls", "bad_tokenization")}})
    for k in ("module_qualified_calls", "repeat_calls", "from_import_name_calls", "from_import_attr_calls", "method_calls", "class_qualified_calls",
              "unresolved_module_calls", "unresolved_attr_calls", "bad_tokenization", "distinct_calls"):
        tot[k] += s[k]
    tot["P2"] += len(p2)
out = {"totals": dict(tot), "tasks": len(rows), "tasks_with_P2": sum(r["P2"] > 0 for r in rows),
       "dev_tasks_with_P2": sum(r["P2"] > 0 for r in rows if r["dev"]), "dev_tasks": sum(r["dev"] for r in rows),
       "distinct_calls_per_task": {q: float(np.percentile([r["distinct_calls"] for r in rows], q)) for q in (50, 90)},
       "competitors_per_P2_median": float(np.median([r["n_comp_median"] for r in rows if r["P2"]]))}
(D / "adapter_census_canonical.json").write_text(json.dumps({"summary": out, "per_task": rows}, indent=1))
print(json.dumps(out, indent=1))
