#!/usr/bin/env python
"""DT-010's pre-registered outcome for one positive-control cell (PLAN/DT-010-POSITIVE-CONTROL.md Section 2).

    python scripts/dt010/pc_outcome.py --artifacts "$MISTILL_DURABLE/artifacts" --pc SmolLM3-3B__mech_pcread__s0 [--json out.json]

LEVEL: the cell's own-heads P2C knock-in recovery at k = 40, the readout median (faithfulness2.json
P2C.knockin["40"].global) -- the number every MISTILL seed (0.789 / 0.774 / 0.750) and every DT-008 / DT-009 cell
(0.385 to 0.464) is reported by.
COMPARISONS: each of the nine DT-008 / DT-009 cells minus the PC cell on their shared notes, with the per-note means of
scripts/m4_paired.per_note (the values m4_paired.py tests); BELOW = more notes lower than higher and a two-sided sign
test (read_mech.sign_p, as m4_paired.py) p < 0.05.
LABEL: REPRODUCES if LEVEL >= 0.70 and all nine are below; DRIFT if LEVEL <= 0.60 or any of the nine is not below;
PARTIAL otherwise.
BESIDE, deciding nothing: the PC cell against each MISTILL seed by the paper's reading rule (below / above when all three
pairs go that way with p < 0.05, level otherwise), and the per-note Pearson correlation with MISTILL seed 0.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m4_paired import per_note  # noqa: E402
from read_mech import sign_p  # noqa: E402

S = "SmolLM3-3B"
NINE = ["mech_randboth_t1__s0", "mech_randboth_t1__s1", "mech_tuniA_t1__s0", "mech_tuniA_t1__s1", "mech_tuni_t1__s0",
        "mech_trand0_t1__s0", "mech_trand1_t1__s0", "mech_trand0A_t1__s0", "mech_trand1A_t1__s0"]
SEEDS = ["mech__s0", "mech__s1", "mech__s2"]
HI, LO = 0.70, 0.60


def level(art: Path, cell: str, kind: str = "P2C", k: int = 40) -> float:
    j = json.loads((art / f"M6-{cell}" / "faithfulness2.json").read_text())
    return float(j[kind]["knockin"][str(k)]["global"])


def notes(art: Path, cell: str, k: int = 40) -> dict:
    return per_note(art / f"M6-{cell}", "P2C", k, "global", 1.0)


def paired(pa: dict, pb: dict) -> dict:
    shared = sorted(set(pa) & set(pb))
    d = [pa[n] - pb[n] for n in shared]
    w = sum(1 for x in d if x > 0); l = sum(1 for x in d if x < 0)
    return {"notes": len(shared), "higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l),
            "median_delta": float(np.median(d)) if d else float("nan"), "mean_delta": float(np.mean(d)) if d else float("nan")}


def direction(r: dict) -> str:
    if r["lower"] > r["higher"] and r["sign_p"] < 0.05:
        return "below"
    if r["higher"] > r["lower"] and r["sign_p"] < 0.05:
        return "above"
    return "level"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--pc", required=True, help="the positive-control cell, e.g. SmolLM3-3B__mech_pcread__s0")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    art, pc = Path(a.artifacts), a.pc
    lv, ppc = level(art, pc), notes(art, pc)
    nine = []
    for c in NINE:
        r = paired(notes(art, f"{S}__{c}"), ppc)
        r.update(cell=c, level=level(art, f"{S}__{c}"), dir=direction(r))
        nine.append(r)
    all_below = all(r["dir"] == "below" for r in nine)
    if lv >= HI and all_below:
        label = "REPRODUCES"
    elif lv <= LO or not all_below:
        label = "DRIFT"
    else:
        label = "PARTIAL"
    seeds = []
    for s in SEEDS:
        r = paired(ppc, notes(art, f"{S}__{s}"))
        r.update(seed=s, level=level(art, f"{S}__{s}"), dir=direction(r))
        seeds.append(r)
    ds = [r["dir"] for r in seeds]
    rule = "below" if all(d == "below" for d in ds) else "above" if all(d == "above" for d in ds) else "level"
    p0 = notes(art, f"{S}__mech__s0"); sh = sorted(set(p0) & set(ppc))
    corr = float(np.corrcoef([ppc[n] for n in sh], [p0[n] for n in sh])[0, 1]) if len(sh) > 2 else float("nan")

    print(f"PC cell {pc}: LEVEL (P2C k = 40, readout median) {lv:.3f} on {len(ppc)} notes; thresholds >= {HI:.2f} / <= {LO:.2f}")
    print(f"nine cells below the PC cell: {sum(r['dir'] == 'below' for r in nine)} of {len(nine)}")
    print(f"**OUTCOME: {label}**")
    print()
    print("| cell (minus the PC cell) | level | notes | higher / lower | sign p | median Δ | mean Δ | reading |")
    print("|---|---|---|---|---|---|---|---|")
    for r in nine:
        print(f"| {r['cell']} | {r['level']:.3f} | {r['notes']} | {r['higher']} / {r['lower']} | {r['sign_p']:.2g} | {r['median_delta']:+.3f} | {r['mean_delta']:+.3f} | {r['dir']} |")
    print()
    print("beside, deciding nothing -- the PC cell minus each MISTILL seed (the paper's reading rule):")
    print("| PC minus | seed level | notes | higher / lower | sign p | median Δ | mean Δ | direction |")
    print("|---|---|---|---|---|---|---|---|")
    for r in seeds:
        print(f"| {r['seed']} | {r['level']:.3f} | {r['notes']} | {r['higher']} / {r['lower']} | {r['sign_p']:.2g} | {r['median_delta']:+.3f} | {r['mean_delta']:+.3f} | {r['dir']} |")
    print(f"by the reading rule the PC cell is **{rule}** against MISTILL; per-note Pearson r with MISTILL s0 {corr:.3f} ({len(sh)} notes)")
    if a.json:
        Path(a.json).write_text(json.dumps({"pc": pc, "level": lv, "n_notes": len(ppc), "label": label, "nine": nine,
                                            "seeds": seeds, "rule_vs_mistill": rule, "pearson_vs_s0": corr}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
