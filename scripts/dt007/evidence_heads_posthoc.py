#!/usr/bin/env python3
"""DT-007 Stage B, the POST-HOC decomposition (PLAN/DT-007-EXPLAIN.md §4 item 12, added 2026-11-01 02:20 EST AFTER reading
B_RESULT_{conf,b1}; descriptive, decides nothing). Numbers only.

The pre-registered primary is a within-note lift (where in the note the pooled heads look); the note share (how much they read the note
at all) moved the other way. This reads the absolute share that combines the two, per event from evidence_heads.py's stored masses:
  a_gwin = m(gwin) / m(all)    the fraction of the pooled attention on the gold note windows
  a_gold = m(gold) / m(all)    ... on the gold spans
per input the mean over its events of the role; the §6 contrasts (codiesp_transfer_read.mean_contrast) plus MISTILL s0 - no-window s0;
and the per-arm levels of the pre-registered key cells copied from B_RESULT_<batch>.json. Never overwrites.

  python scripts/dt007/evidence_heads_posthoc.py --root $A/DT-007/B --batch conf --result $A/DT-007/B_RESULT_conf.json --out $A/DT-007/B_POSTHOC_conf
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import GROUPS, SEEDS, mean_contrast                    # noqa: E402
from evidence_heads_read import MISTILL, NOWIN, load                              # noqa: E402

CELLS = [("sup", "window", "a_gwin"), ("sup", "window", "a_gold"), ("sup", "P2C", "a_gwin"), ("own", "window", "a_gwin"), ("own", "P2C", "a_gwin"),
         ("teacher", "window", "a_gwin")]
KEY = ["sup|window|L_gwin", "sup|window|s_note", "sup|P2C|L_gwin", "own|window|L_gwin", "own|P2C|L_gwin", "teacher|window|L_gwin", "teacher|window|s_note"]
SHOW = ["Qwen3-4B__mech__s0", "Qwen3-4B__mech__s1", "Qwen3-4B__mech__s2", "Qwen3-4B__vanilla_bf16__s0", "Qwen3-4B__vanilla_bf16__s1", "Qwen3-4B__vanilla_bf16__s2",
        "Qwen3-4B__mech_randheads_pool0_l0.3__s0", "Qwen3-4B__mech_randheads_pool0_l0.3__s1", "Qwen3-4B__mech_randheads_pool0_l0.3__s2", NOWIN, "base-Qwen3-4B", "teacher"]


def per_input(recs, pool, role, q):
    x = q.split("_", 1)[1]; out = {}
    for r in recs:
        v = [e["mass"][pool][x] / e["mass"][pool]["all"] for e in r.get("events", []) if e["role"] == role and pool in e["mass"] and e["mass"][pool]["all"] > 0]
        if v:
            out[r["input"]] = float(np.mean(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", required=True); ap.add_argument("--result", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    arms = load(a.root, a.batch); base = json.loads(Path(a.result).read_text())
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §4 item 12 (POST-HOC, added after reading B_RESULT; descriptive)", "batch": a.batch, "levels": {}, "contrasts": {},
           "key_levels": {k: {arm: base["levels"].get(k, {}).get(arm, {}).get("mean") for arm in SHOW if base["levels"].get(k, {}).get(arm)} for k in KEY}}
    for cell in CELLS:
        key = "|".join(cell); vals = {arm: v for arm, recs in arms.items() if (v := per_input(recs, *cell))}
        res["levels"][key] = {arm: float(np.mean(list(v.values()))) for arm, v in vals.items() if arm in SHOW}
        res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[pa.format(s)] for s in SEEDS if pa.format(s) in vals}; B = {s: vals[pb.format(s)] for s in SEEDS if pb.format(s) in vals}
            if set(A) & set(B):
                c = mean_contrast(A, B); c["detected"] = bool(c["ci95"][0] > 0); res["contrasts"][key][g] = c
        if NOWIN in vals and MISTILL[0] in vals:
            c = mean_contrast({0: vals[MISTILL[0]]}, {0: vals[NOWIN]}); c["detected"] = bool(c["ci95"][0] > 0); res["contrasts"][key]["mistill_s0_minus_nowindow_s0"] = c
    f = lambda c: f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    md = [f"# DT-007 Stage B — POST-HOC decomposition, batch {a.batch} (PLAN §4 item 12; added after reading B_RESULT; descriptive, decides nothing)\n",
          "a_x = the fraction of ALL the pooled attention landing on x (gold windows / gold spans); per input the mean over the role's events.\n",
          "| cell | levels (mean over inputs) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{k.replace('Qwen3-4B__', '')} {v:.4f}" for k, v in lv.items()) + " |")
    md += ["", "| cell | contrast | n | mean [95 %] | median | above / below |", "|---|---|---|---|---|---|"]
    for key, cs in res["contrasts"].items():
        for g, c in cs.items():
            md.append(f"| {key} | {g} | {c['n_inputs']} | {f(c)} | {c['median']:+.4f} | {c['sign']['pos']} / {c['sign']['neg']} |")
    md += ["", "Pre-registered key cells, per-arm means copied from B_RESULT (no recomputation):", "", "| cell | levels |", "|---|---|"]
    for k, lv in res["key_levels"].items():
        md.append(f"| {k} | " + "; ".join(f"{arm.replace('Qwen3-4B__', '')} {v:.3f}" for arm, v in lv.items() if v is not None) + " |")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
