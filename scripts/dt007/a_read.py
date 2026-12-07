#!/usr/bin/env python3
"""DT-007 Stage A -- THE read (PLAN/DT-007-EXPLAIN.md §3, pre-registered 2026-11-01 before any output). Counts and rates only.

Per arm (the units of a_units.py on one batch):
  q   = quoted / n over the input's emitted gold codes with an X row (the frozen evidence-follow rule, DT-006 §3)
  qp  = (quoted + paraphrased) / n over the same units
  t   = named / emitted over every emitted code (traceability: the code occurs in the reasoning)
pooled rates with the frozen reader's input-clustered bootstrap (evidence_follow.boot_rate), beside the two controls (unemitted gold
codes; emitted non-gold codes against another document's evidence = the chance level).
Contrasts: the §6 seed-paired groups (codiesp_transfer_read.GROUPS) on the per-input values, with codiesp_transfer_read.mean_contrast
(per input the seed-averaged difference on the common support; mean with the 10,000-draw input bootstrap, seed 0; median; sign test;
Wilcoxon). Detected = interval above 0 (descriptive; no threshold). Room: a measure whose bf16 MISTILL and bf16 CoT-KD group rates (mean
of the seeds' pooled rates) both lie >= 0.95 or both <= 0.05 is flagged no-room.
Self-check (playbook rule 59): every arm's pooled counts must equal the frozen reader's own EVFOLLOW_<batch>.json exactly; any
mismatch -> exit 3 and nothing written. An existing output is never overwritten.

  python scripts/dt007/a_read.py --root $A/DT-007/A --batch conf --out $A/DT-007/A_RESULT_conf
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt006")); sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp"))
from codiesp_transfer_read import DESCRIPTIVE, GROUPS, PRIMARY, SEEDS, mean_contrast   # noqa: E402  (the §6 groups and statistic)
from evidence_follow import boot_rate                                                   # noqa: E402  (the frozen reader's bootstrap)

REFERENCE = ("teacher",) + tuple(DESCRIPTIVE)
SMOL = ("SmolLM3-3B__mech__s0", "SmolLM3-3B__mech__s1", "SmolLM3-3B__mech__s2", "SmolLM3-3B__vanilla_bf16__s0", "SmolLM3-3B__vanilla__s0",
        "SmolLM3-3B__vanilla__s1", "SmolLM3-3B__mech_randheads_t1__s0", "base-SmolLM3-3B")
MEASURES = ("q", "qp", "t")
ROOM_HI, ROOM_LO = 0.95, 0.05


def load_arm(root, arm, batch):
    """(per-input {measure: {input: value}}, pooled {measure: boot_rate}, controls, summary) or None when the arm has no units."""
    d = Path(root) / arm
    uf, sf, ef = d / f"units_{batch}.jsonl", d / f"units_{batch}.summary.json", d / f"EVFOLLOW_{batch}.json"
    if not uf.exists():
        return None
    rows = [json.loads(l) for l in uf.read_text().splitlines() if l.strip()]
    summ = json.loads(sf.read_text()); frozen = json.loads(ef.read_text())
    mism = [g for g in summ["counts"] if summ["counts"][g] != frozen["groups"][g]["counts"]]
    mism += [k for k in ("n_used", "n_invalid_answer", "n_missing") if summ[k] != frozen[k]]
    per = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))           # ex -> group -> [quoted, paraphrased, n]
    em = defaultdict(lambda: [0, 0])                                     # ex -> [named, emitted]
    for r in rows:
        if r["group"] == "emitted":
            em[r["ex"]][0] += int(r["named"]); em[r["ex"]][1] += 1
        else:
            c = per[r["ex"]][r["group"]]; c[0] += r["cls"] == "quoted"; c[1] += r["cls"] == "paraphrased"; c[2] += 1
    vals = {m: {} for m in MEASURES}
    for ex, g in per.items():
        q, p, n = g["emitted_gold"]
        if n:
            vals["q"][ex] = q / n; vals["qp"][ex] = (q + p) / n
    for ex, (nm, ne) in em.items():
        if ne:
            vals["t"][ex] = nm / ne
    pooled = {"q": boot_rate([tuple(per[ex]["emitted_gold"][i] for i in (0, 2)) for ex in per if per[ex]["emitted_gold"][2]], "q"),
              "qp": boot_rate([(per[ex]["emitted_gold"][0] + per[ex]["emitted_gold"][1], per[ex]["emitted_gold"][2]) for ex in per if per[ex]["emitted_gold"][2]], "qp"),
              "t": boot_rate([tuple(v) for v in em.values() if v[1]], "t")}
    controls = {g: boot_rate([(per[ex][g][0], per[ex][g][2]) for ex in per if per[ex][g][2]], g) for g in ("unemitted_gold", "emitted_nongold_chance")}
    return {"vals": vals, "pooled": pooled, "controls": controls, "summary": summ, "self_check_mismatch": mism}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists() or Path(a.out + ".md").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    names = sorted({p.format(s) for pair in GROUPS.values() for p in pair for s in SEEDS}) + list(REFERENCE) + list(SMOL)
    arms = {}
    for arm in names:
        v = load_arm(a.root, arm, a.batch)
        if v is not None:
            arms[arm] = v
    bad = {arm: v["self_check_mismatch"] for arm, v in arms.items() if v["self_check_mismatch"]}
    if bad:
        print(f"SELF-CHECK FAILED (per-unit counts differ from the frozen reader's): {bad}"); return 3
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §3 (pre-registered 2026-11-01)", "batch": a.batch, "arms": {}, "contrasts": {}, "room": {},
           "missing": [x for x in names if x not in arms and x not in SMOL], "self_check": "every arm's pooled counts equal the frozen reader's"}
    for arm, v in arms.items():
        s = v["summary"]
        res["arms"][arm] = {"n_used": s["n_used"], "n_invalid_answer": s["n_invalid_answer"], "n_missing": s["n_missing"],
                            "pooled": v["pooled"], "controls": v["controls"]}
    for g, (pa, pb) in GROUPS.items():
        res["contrasts"][g] = {}
        for m in MEASURES:
            A = {s: arms[pa.format(s)]["vals"][m] for s in SEEDS if pa.format(s) in arms}
            B = {s: arms[pb.format(s)]["vals"][m] for s in SEEDS if pb.format(s) in arms}
            if set(A) & set(B):
                c = mean_contrast(A, B); c["detected"] = bool(c.get("ci95") and c["ci95"][0] > 0)
                res["contrasts"][g][m] = c
            else:
                res["contrasts"][g][m] = {"n_inputs": 0, "note": "no complete seed pair"}
    pa, pb = GROUPS[PRIMARY]
    for m in MEASURES:
        ga = [arms[pa.format(s)]["pooled"][m]["rate"] for s in SEEDS if pa.format(s) in arms and arms[pa.format(s)]["pooled"][m]["rate"] is not None]
        gb = [arms[pb.format(s)]["pooled"][m]["rate"] for s in SEEDS if pb.format(s) in arms and arms[pb.format(s)]["pooled"][m]["rate"] is not None]
        if ga and gb:
            ra, rb = float(np.mean(ga)), float(np.mean(gb))
            res["room"][m] = {"mistill_rate": ra, "cotkd_rate": rb, "no_room": bool((ra >= ROOM_HI and rb >= ROOM_HI) or (ra <= ROOM_LO and rb <= ROOM_LO))}
    f = lambda r: "—" if r["rate"] is None else f"{r['rate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    md = [f"# DT-007 Stage A — spontaneous evidence in the existing generations, batch {a.batch} (PLAN §3; the frozen read)\n",
          "q = the reasoning quotes the gold X evidence of an emitted gold code; qp = quoted or paraphrased; t = an emitted code is named in the reasoning. "
          "Pooled rates, input-clustered bootstrap. Controls: unemitted gold codes (qp), emitted non-gold codes against another document's evidence (chance, qp).\n",
          "| arm | used / invalid | q | qp | t | unemitted gold (qp) | chance (qp) |", "|---|---|---|---|---|---|---|"]
    for arm, v in res["arms"].items():
        p, c = v["pooled"], v["controls"]
        md.append(f"| {arm} | {v['n_used']} / {v['n_invalid_answer']} | {f(p['q'])} | {f(p['qp'])} | {f(p['t'])} | {f(c['unemitted_gold'])} | {f(c['emitted_nongold_chance'])} |")
    md += ["", "| contrast (seed-paired) | measure | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for g, cs in res["contrasts"].items():
        for m, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {g} | {m} | — | {c.get('note', 'n/a')} | | | | — |"); continue
            md.append(f"| {g} | {m} | {c['n_inputs']} | {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['median']:+.3f} | "
                      f"{c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    md.append("\nroom (bf16 MISTILL / bf16 CoT-KD group rates): " + "; ".join(f"{m} {r['mistill_rate']:.3f} / {r['cotkd_rate']:.3f}{' NO ROOM' if r['no_room'] else ''}" for m, r in res["room"].items()))
    if res["missing"]:
        md.append(f"\nmissing arms: {res['missing']}")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
