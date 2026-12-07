"""DT-005 reassessment (c), record §4.9: raw teacher-forced margins at the teacher's events, per model, task and site, and the paired
student - teacher margin per event (events aligned by input, kind and index; inputs whose event counts differ are left out of the
pairing and counted). Reads the existing M1 outputs (margins.jsonl); pure Python (no numpy), bootstrap over inputs.
  python scripts/dt005/reassess_margins.py <artifacts/DT-005> <out.json>"""
import json, random, statistics as st, sys
from pathlib import Path

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CELLS = [  # (label, teacher margins dir, {student: margins dir})
    ("EURLEX b0", "eurlex_t/M1-Qwen3-14B-b0", {m: f"eurlex_t/M1-{m}-b0" for m in ("Qwen3-4B", "SmolLM3-3B", "Qwen3-1.7B")}),
    ("EURLEX b1", "eurlex_t/M1-Qwen3-14B-b1", {m: f"eurlex_t/M1-{m}-b1" for m in ("Qwen3-4B", "SmolLM3-3B", "Qwen3-1.7B")}),
    ("programming b0", "bigcodebench/M1T-Qwen3-14B-b0", {m: f"bigcodebench_tci/M1-{m}-b0" for m in ("Qwen3-4B", "SmolLM3-3B", "Qwen3-1.7B")}),
]
KEYS = ("P2C@trace", "P2C@final", "P2@trace", "P2@final")


def load(d):
    return {r["example_id"]: r["margins"] for r in map(json.loads, (A / d / "margins.jsonl").read_text().splitlines())}


def boot_mean(xs, n=10000, seed=0):
    rng = random.Random(seed)
    ms = sorted(st.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return st.fmean(xs), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def describe(vals):
    return {"n_events": len(vals), "median": round(st.median(vals), 3) if vals else None,
            "frac_positive": round(sum(v > 0 for v in vals) / len(vals), 3) if vals else None,
            "frac_under_2_nats": round(sum(v < 2 for v in vals) / len(vals), 3) if vals else None}


res = {}
for label, tdir, sdirs in CELLS:
    T = load(tdir)
    res[label] = {}
    for key in KEYS:
        row = {"teacher": describe([v for m in T.values() for v in m.get(key, [])])}
        for s, sdir in sdirs.items():
            S = load(sdir)
            row[s] = describe([v for m in S.values() for v in m.get(key, [])])
            per_input, diffs, skipped = [], [], 0
            for ex, tm in T.items():
                a, b = tm.get(key, []), S.get(ex, {}).get(key)
                if b is None or len(a) != len(b):
                    skipped += 1 if a else 0
                    continue
                if a:
                    d = [y - x for x, y in zip(a, b)]
                    diffs += d; per_input.append(st.fmean(d))
            if per_input:
                m, lo, hi = boot_mean(per_input)
                row[s]["paired_vs_teacher"] = {"inputs": len(per_input), "inputs_unpaired": skipped, "median_event_diff": round(st.median(diffs), 3),
                                               "mean_input_diff": round(m, 3), "ci95": [round(lo, 3), round(hi, 3)]}
        res[label][key] = row
OUT.write_text(json.dumps(res, indent=1))
for label, rows in res.items():
    print(f"## {label}")
    print("| site | model | events | median margin | > 0 | < 2 nats | student − teacher: median per event; mean per input [95%] (inputs) |")
    print("|---|---|---|---|---|---|---|")
    for key, row in rows.items():
        for who, r in row.items():
            p = r.get("paired_vs_teacher")
            ps = f"{p['median_event_diff']:+.2f}; {p['mean_input_diff']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] ({p['inputs']})" if p else "—"
            print(f"| {key} | {who} | {r['n_events']} | {r['median']} | {r['frac_positive']} | {r['frac_under_2_nats']} | {ps} |")
