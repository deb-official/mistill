"""DT-005 screen: tabulate a trace-site assay dir (argv[1]: artifacts/DT-005/bigcodebench_tci or eurlex_to): per model and kind at k = 40 -- medians (the paper's statistic), the reader's
bootstrap means, inputs ranked > random, split halves, necessity; the student / teacher median ratio; M1 at the trace site."""
import json, statistics as st
from pathlib import Path

import os, sys
O = Path(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("MISTILL_DURABLE", "."), "artifacts/DT-005/bigcodebench_tci"))
MODELS = [("Qwen3-14B (teacher)", "CAUSAL_b1", None), ("Qwen3-4B", "CAUSAL-S-Qwen3-4B-b1", "Qwen3-4B"),
          ("SmolLM3-3B", "CAUSAL-S-SmolLM3-3B-b1", "SmolLM3-3B"), ("Qwen3-1.7B", "CAUSAL-S-Qwen3-1.7B-b1", "Qwen3-1.7B")]
f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
med = {}
for kind in ("P2C", "P2"):
    print(f"\n## {kind} at the trace site, k = 40 (heads ranked on b0's trace-site events; b1, all 80)")
    print("| model | inputs evaluable / run | events (no donor) | ceiling max | median knock-in (random) | median necessity | knock-in ranked − random | inputs > random | halves | necessity ranked − random |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, f, _ in MODELS:
        p = O / f"{f}_{kind}.json"
        if not p.exists():
            print(f"| {name} | — (missing) |"); continue
        j = json.loads(p.read_text()); s = j["summary"]; b = s["by_k"]["40"]; per = j["per_input"]
        r = [x["rec_global@40"] for x in per]; rr = [x["rec_random@40"] for x in per]; nn = [x["nec_global@40"] for x in per]
        med[(name, kind)] = st.median(r)
        print(f"| {name} | {s['inputs_evaluable']} / {s['inputs_run']} | {s['events']} ({s['events_without_donor']}) | {s['ceiling_abs_max']:.3f} | "
              f"{st.median(r):.3f} ({st.median(rr):.3f}) | {st.median(nn):.3f} | {f3(b['rec']['global_minus_random'])} | "
              f"{b['rec']['global_beats_random_inputs']} / {b['rec']['n_inputs']} | {b['rec']['split_half_diff'][0]:+.3f} / {b['rec']['split_half_diff'][1]:+.3f} | "
              f"{f3(b['nec']['global_minus_random'])} |")
print("\n## student / teacher median knock-in (trace site, k = 40)")
for kind in ("P2C", "P2"):
    t = med.get(("Qwen3-14B (teacher)", kind))
    print(kind, {n: round(med[(n, kind)] / t, 2) for n, _, s in MODELS if s and (n, kind) in med and t})
print("\n## M1 (teacher-forced margin agreement at the teacher's events): n events, share positive, median margin")
for _, _, s in MODELS:
    for b in ("b0", "b1"):
        p = O / f"M1-{s}-{b}" / "mechanism.json"
        if s and p.exists():
            j = json.loads(p.read_text())
            print(s, b, {k: (j[k]["n_events"], round(j[k]["frac_positive"], 3)) for k in ("P2@trace", "P2C@trace", "P2@final", "P2C@final") if k in j and j[k].get("n_events")})
