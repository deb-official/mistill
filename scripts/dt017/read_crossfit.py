#!/usr/bin/env python3
"""Read DT-017 primary patient-cross-fitted teacher results, aggregates only."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt015"))
import read_e as E  # noqa: E402
if __package__:
    from .folds import patient_id  # noqa: E402
else:
    from folds import patient_id  # noqa: E402

KINDS = ("P1", "P2", "P2C")


def collapse(notes):
    groups = defaultdict(list)
    for name, stats in notes.items():
        groups[patient_id(name)].append(stats)
    out = {}
    for patient, variants in groups.items():
        keys = set().union(*(set(v) for v in variants))
        out[patient] = {
            key: {stat: float(np.mean([v[key][stat] for v in variants if key in v and stat in v[key]]))
                  for stat in set().union(*(set(v.get(key, {})) for v in variants))}
            for key in keys
        }
    return out


def boot_ci(notes, kind, k, config, stat, n_boot=10_000, seed=0):
    values = np.asarray([stats[(kind, k, config)][stat] for stats in notes.values()
                         if (kind, k, config) in stats and stat in stats[(kind, k, config)]])
    if not len(values):
        return {"mean": None, "lo": None, "hi": None, "median": None, "notes": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()), "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)), "median": float(np.median(values)), "notes": len(values),
    }


def augment(recs):
    stats = E.note_stats(recs)
    ev, byk, kind_of = defaultdict(dict), defaultdict(dict), {}
    for row in recs:
        kind_of[row["event"]] = row["kind"]
        if "k" in row:
            byk[(row["event"], row["k"])][row["config"]] = row
        else:
            ev[row["event"]][row["config"]] = row
    for i, cfgs in ev.items():
        if "clean" not in cfgs or "corr" not in cfgs or "all" not in cfgs:
            continue
        clean, corr, allm = cfgs["clean"]["margin"], cfgs["corr"]["margin"], cfgs["all"]["margin"]
        for (event, k), configs in byk.items():
            if event != i:
                continue
            for name, row in configs.items():
                key = (kind_of[event], k, name)
                if name.startswith("nec_") and abs(clean) > 1e-6:
                    stats[key].setdefault("raw_nec", []).append(clean - row["margin"])
                elif name.startswith("ki_") and allm - corr > E.MIN_RANGE:
                    stats[key].setdefault("raw_ki", []).append(row["margin"] - corr)
                    stats[key].setdefault("range", []).append(allm - corr)
    for values in stats.values():
        for stat in ("raw_nec", "raw_ki", "range"):
            if stat in values:
                values[stat] = float(np.mean(values[stat]))
    return stats


def load(root: Path):
    return {nd.name: augment([json.loads(line) for line in (nd / "patch_e.jsonl").read_text().splitlines()])
            for nd in sorted(root.iterdir()) if (nd / "pass_e.done").exists()}


def display(kind):
    return ("global_tn", "lmrandom_tn", "random_tn") if kind == "P1" else ("global", "lmrandom", "random")


def cells(notes, n_boot, seed):
    out = {}
    for kind in KINDS:
        global_cfg, layer, random = display(kind)
        for k in (8, 40):
            configs = [global_cfg, "bottom" if global_cfg == "global" else "bottom_tn",
                       f"{layer}_0", f"{layer}_1", f"{random}_0", f"{random}_1"]
            for cfg in configs:
                for stat in ("nec_raw", "nec_floor", "ros", "flips", "raw_nec", "ki", "raw_ki", "range"):
                    if stat in ("ki", "raw_ki", "range"):
                        actual = f"ki_{cfg}"
                    elif stat in ("nec_raw", "nec_floor", "ros", "flips", "raw_nec"):
                        actual = f"nec_all_{cfg}"
                    else:
                        actual = cfg
                    out[f"{kind}|{k}|{cfg}|{stat}"] = {
                        **E.cell(notes, kind, k, actual, stat), **boot_ci(notes, kind, k, actual, stat, n_boot, seed),
                    }
            for control in (f"{layer}_0", f"{layer}_1", f"{random}_0", f"{random}_1"):
                for stat in ("nec_floor", "ros", "ki", "raw_ki"):
                    if stat in ("ki", "raw_ki"):
                        a, b = f"ki_{global_cfg}", f"ki_{control}"
                    else:
                        a, b = f"nec_all_{global_cfg}", f"nec_all_{control}"
                    out[f"{kind}|{k}|{global_cfg}_vs_{control}|{stat}"] = E.wins(notes, kind, k, a, b, stat)
    return out


def reading(folds, reference):
    out = {}
    for kind in KINDS:
        global_cfg, layer, _ = display(kind)
        for k in (8, 40):
            prefix = f"{kind}|{k}|{global_cfg}"
            global_cells = [folds[name][f"{prefix}|ki"] for name in ("A", "B")]
            layer_controls = [folds["pooled"][f"{prefix}_vs_{layer}_{j}|ki"] for j in (0, 1)]
            if any(cell["median"] is None for cell in global_cells):
                out[f"{kind}|{k}"] = {
                    "replicates": False, "preserved_within_0_10": False,
                    "per_fold_recovery": [cell["median"] for cell in global_cells],
                    "reference_median": reference[f"{prefix}|ki"]["median"],
                }
                continue
            signs = [(cell["median"] > 0) - (cell["median"] < 0) for cell in global_cells]
            out[f"{kind}|{k}"] = {
                "replicates": all(cell["median"] > 0 for cell in global_cells)
                              and all(w["sign_p"] < 0.05 and w["wins"] * 2 > w["notes"] for w in layer_controls)
                              and len(set(signs)) == 1,
                "preserved_within_0_10": (False if folds["pooled"][f"{prefix}|ki"]["median"] is None
                                             or reference[f"{prefix}|ki"]["median"] is None else
                                             abs(folds["pooled"][f"{prefix}|ki"]["median"]
                                                 - reference[f"{prefix}|ki"]["median"]) <= 0.10),
                "per_fold_recovery": [cell["median"] for cell in global_cells],
                "reference_median": reference[f"{prefix}|ki"]["median"],
            }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--stored-reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    root = Path(args.root)
    notes = {}
    for fold in ("A", "B"):
        raw = load(root / f"E-fold{fold}")
        if len(raw) != 50:
            raise SystemExit(f"fold {fold}: expected 50 traces, found {len(raw)}")
        notes[fold] = collapse(raw)
        if len(notes[fold]) != 47:
            raise SystemExit(f"fold {fold}: expected 47 patients, found {len(notes[fold])}")
    pooled = {}
    for fold in ("A", "B"):
        for patient, stats in notes[fold].items():
            if patient in pooled:
                raise SystemExit("patient appears in both folds")
            pooled[patient] = stats
    reference = collapse(load(Path(args.stored_reference)))
    result = {
        "folds": {fold: cells(notes[fold], args.n_boot, args.seed) for fold in ("A", "B")},
        "pooled": cells(pooled, args.n_boot, args.seed),
        "reference": cells(reference, args.n_boot, args.seed),
    }
    result["reading"] = reading({"A": result["folds"]["A"], "B": result["folds"]["B"], "pooled": result["pooled"]}, result["reference"])
    text = json.dumps(result, indent=1, allow_nan=False) + "\n"
    if "mimic_" in text:
        raise SystemExit("note identifier in public output")
    Path(args.out).write_text(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
