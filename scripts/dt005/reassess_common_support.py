"""DT-005 reassessment (d), record §4.9: knock-in recovery and necessity of each model's own ranked top-k on COMMON SUPPORT -- the
events evaluable (a donor, all-heads - corrupt >= 1 nat) for the teacher and the student alike -- beside each model's own population,
with the recovered margin in nats (patched - corrupt) and the denominator (all - corrupt). Events are matched across models by
identity (kind, item, alternative, mention, character offset, site), so token-mode students (SmolLM3) match where their event falls
on the same character. Same per-event and per-input definitions as screen_causal_read.py (per-input mean over events; medians and
means over inputs; inputs ranked > random). Pure Python; run on AICR CPU.
  python scripts/dt005/reassess_common_support.py <artifacts/DT-005> <task dir: eurlex_to | bigcodebench_tci> <kind> <out prefix>"""
import json, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

A, TASK, KIND, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
MODELS = {"teacher": "HD-assess-b1", "Qwen3-4B": "HD-S-Qwen3-4B-assess-b1", "SmolLM3-3B": "HD-S-SmolLM3-3B-assess-b1",
          "Qwen3-1.7B": "HD-S-Qwen3-1.7B-assess-b1"}
KS = (8, 40)


def load(run):
    out = {}                                              # (input, identity) -> {config@k: margin}
    for d in sorted(p for p in (A / TASK / run).iterdir() if (p / "pass2.done").exists()):
        ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]
        recs = defaultdict(dict)
        for l in (d / "patch2.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["kind"] == KIND:
                recs[r["event"]][r["config"] + (f"@{r['k']}" if "k" in r else "")] = r.get("margin")
        for i, c in recs.items():
            e = ev[i]
            ident = (e["kind"], e["code"], e.get("sibling", ""), e.get("mention_index", -1), e.get("char_index", 0), e.get("site", ""))
            out[(d.name, ident)] = c
    return out


def evaluable(c):
    return "corr" in c and c["all"] - c["corr"] >= 1.0


def per_input(data, keys):
    by = defaultdict(lambda: defaultdict(list))
    for key in keys:
        c = data[key]; mc, mr, ma = c["clean"], c["corr"], c["all"]
        for k in KS:
            for s in ("global", "random"):
                if f"ki_{s}@{k}" in c:
                    by[key[0]][f"rec_{s}@{k}"].append((c[f"ki_{s}@{k}"] - mr) / (ma - mr))
                if f"nec_{s}@{k}" in c and abs(mc) > 1e-6:
                    by[key[0]][f"nec_{s}@{k}"].append((mc - c[f"nec_{s}@{k}"]) / abs(mc))
            if f"ki_global@{k}" in c:
                by[key[0]][f"nats_global@{k}"].append(c[f"ki_global@{k}"] - mr)
        by[key[0]]["range"].append(ma - mr)
    return {ex: {m: st.fmean(v) for m, v in d.items()} for ex, d in by.items()}


def summ(pi, k):
    g = [p[f"rec_global@{k}"] for p in pi.values() if f"rec_global@{k}" in p and f"rec_random@{k}" in p]
    r = [p[f"rec_random@{k}"] for p in pi.values() if f"rec_global@{k}" in p and f"rec_random@{k}" in p]
    n = [p[f"nec_global@{k}"] for p in pi.values() if f"nec_global@{k}" in p]
    nats = [p[f"nats_global@{k}"] for p in pi.values() if f"nats_global@{k}" in p]
    rg = [p["range"] for p in pi.values()]
    diff = [a - b for a, b in zip(g, r)]
    rng = random.Random(0)
    bs = sorted(st.fmean(rng.choices(diff, k=len(diff))) for _ in range(10000)) if diff else []
    return {"inputs": len(g), "rec_median": round(st.median(g), 3) if g else None, "rec_mean": round(st.fmean(g), 3) if g else None,
            "random_median": round(st.median(r), 3) if r else None, "nec_median": round(st.median(n), 3) if n else None,
            "ranked_minus_random_mean": round(st.fmean(diff), 3) if diff else None,
            "ci95": [round(bs[250], 3), round(bs[9749], 3)] if bs else None, "inputs_ranked_gt_random": sum(d > 0 for d in diff),
            "recovered_nats_median": round(st.median(nats), 2) if nats else None, "range_nats_median": round(st.median(rg), 2) if rg else None}


data = {m: load(run) for m, run in MODELS.items() if (A / TASK / run).exists()}
ev = {m: {key for key, c in d.items() if evaluable(c)} for m, d in data.items()}
res = {"task": TASK, "kind": KIND, "events_evaluable": {m: len(v) for m, v in ev.items()}, "own": {}, "pairwise": {}, "all_models": {}}
for m in data:
    res["own"][m] = {str(k): summ(per_input(data[m], ev[m]), k) for k in KS}
for m in data:
    if m == "teacher":
        continue
    common = ev["teacher"] & ev[m]
    res["pairwise"][m] = {"common_events": len(common), "teacher_only": len(ev["teacher"] - ev[m]), "student_only": len(ev[m] - ev["teacher"]),
                          "teacher": {str(k): summ(per_input(data["teacher"], common), k) for k in KS},
                          "student": {str(k): summ(per_input(data[m], common), k) for k in KS}}
allc = set.intersection(*ev.values())
res["all_models"] = {"common_events": len(allc), **{m: {str(k): summ(per_input(data[m], allc), k) for k in KS} for m in data}}
Path(OUT + ".json").write_text(json.dumps(res, indent=1))
L = [f"# Common-support recovery — {TASK}, {KIND} (b1; each model's own ranked top-k; k = 40 unless stated)\n",
     "evaluable events: " + ", ".join(f"{m} {n}" for m, n in res["events_evaluable"].items()) + "\n",
     "| population | model | inputs | median recovery (random) | mean | ranked − random [95%] | inputs > random | median necessity | recovered nats (median) | range nats (median) |",
     "|---|---|---|---|---|---|---|---|---|---|"]
row = lambda pop, m, s: (f"| {pop} | {m} | {s['inputs']} | {s['rec_median']} ({s['random_median']}) | {s['rec_mean']} | {s['ranked_minus_random_mean']} "
                         f"[{s['ci95'][0] if s['ci95'] else ''}, {s['ci95'][1] if s['ci95'] else ''}] | {s['inputs_ranked_gt_random']} / {s['inputs']} | "
                         f"{s['nec_median']} | {s['recovered_nats_median']} | {s['range_nats_median']} |")
for m in data:
    L.append(row("own", m, res["own"][m]["40"]))
for m, p in res["pairwise"].items():
    L.append(row(f"common with teacher ({p['common_events']} events)", "teacher", p["teacher"]["40"]))
    L.append(row(f"common with teacher ({p['common_events']} events)", m, p["student"]["40"]))
for m in data:
    L.append(row(f"common to all four ({res['all_models']['common_events']} events)", m, res["all_models"][m]["40"]))
Path(OUT + ".md").write_text("\n".join(L) + "\n")
print("\n".join(L))
