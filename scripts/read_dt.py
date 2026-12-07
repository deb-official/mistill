"""Read the DT grid into the main-table skeleton (DT-000 §5.6).

Inputs: artifacts/DT-000/eval/<run>/metrics.json (eval_student.py), optional
<run>/mechanism.json (eval_mechanism.py) and <run>/las.json (las_simulator.py score), with
run names  <student>__<arm>__s<seed>  (base and teacher rows: seed 0 only).

Per (student, arm): mean over seeds of every headline metric, the between-seed sd, and --
against a reference arm on identical test notes -- the paired bootstrap 95% CI and the
Wilcoxon p of the per-note differences (seed-averaged per note first, so the paired unit is
the note and the between-seed variance enters through the seed mean). Rank inversions are
left standing. Writes dt_table.json and prints the table; nothing is transcribed by hand.
"""
from __future__ import annotations

import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.metrics import paired_bootstrap, wilcoxon_p  # noqa: E402

# Every metric the eval writes, so the walkthrough can be generated rather than transcribed.
HEAD = ["micro_f1", "micro_p", "micro_r", "macro_f1", "head_macro_f1", "tail_macro_f1",
        "P@8", "P@15", "R@8", "R@15", "PSP@8", "PSP@15", "PSnDCG@8", "PSnDCG@15",
        "teacher_trace_ppl_median", "bleu4_mean", "LAS", "las_f1_rationale", "las_f1_note_only",
        "answer_valid_rate", "hit_cap_rate", "mean_gen_tokens",
        "M1_P1", "M1_P2", "M1_P2C", "M1_NULL",
        "M1_P1_median", "M1_P2_median", "M1_P2C_median", "M1_NULL_median",
        "M1_P1_gold", "M1_P2_gold", "M1_P2C_gold"]
PAIRED = {"micro_f1": "micro_f1", "P@15": "per_instance_P@15", "PSP@15": "per_instance_PSP@15", "bleu4_mean": "bleu4", "LAS": "las"}

# Paper-facing groups: (heading, [(column key, printed label, decimals)]).
GROUPS = [
    ("Task metrics (external)", [("micro_f1", "micro-F1", 3), ("micro_p", "micro-P", 3), ("micro_r", "micro-R", 3),
                                 ("macro_f1", "macro-F1", 3), ("head_macro_f1", "head macro-F1", 3), ("tail_macro_f1", "tail macro-F1", 3)]),
    ("Ranking and propensity-scored metrics", [("P@8", "P@8", 3), ("P@15", "P@15", 3), ("R@8", "R@8", 3), ("R@15", "R@15", 3),
                                               ("PSP@8", "PSP@8", 3), ("PSP@15", "PSP@15", 3), ("PSnDCG@8", "PSnDCG@8", 3), ("PSnDCG@15", "PSnDCG@15", 3)]),
    ("Fidelity to the teacher", [("teacher_trace_ppl_median", "teacher-trace PPL", 3), ("bleu4_mean", "BLEU-4", 3),
                                 ("LAS", "LAS", 3), ("las_f1_rationale", "F1(note+rationale)", 3), ("las_f1_note_only", "F1(note)", 3)]),
    ("Generation behaviour", [("answer_valid_rate", "valid rate", 3), ("hit_cap_rate", "hit-cap rate", 3), ("mean_gen_tokens", "mean gen tokens", 0)]),
    ("Mechanism M1 — P(margin > 0) at teacher events, and median margin (nats)",
     [("M1_P1", "P1 pos", 3), ("M1_P1_median", "P1 med", 2), ("M1_P2", "P2 pos", 3), ("M1_P2_median", "P2 med", 2),
      ("M1_P2C", "P2C pos", 3), ("M1_P2C_median", "P2C med", 2), ("M1_NULL", "NULL pos", 3), ("M1_NULL_median", "NULL med", 2)]),
    ("Mechanism M1 — P(margin > 0) restricted to events whose target is a gold code",
     [("M1_P1_gold", "P1 gold", 3), ("M1_P2_gold", "P2 gold", 3), ("M1_P2C_gold", "P2C gold", 3)]),
]


def load_run(d: Path):
    if not (d / "metrics.json").exists():
        return None
    m = json.loads((d / "metrics.json").read_text())
    row = {k: m.get(k, float("nan")) for k in HEAD if k in m}
    per = dict(m.get("per_instance", {}))
    if (d / "las.json").exists():
        l = json.loads((d / "las.json").read_text())
        row["LAS"] = l["LAS"]; per["las"] = [x["las"] for x in l["per_instance"]]
        row["las_f1_rationale"] = l.get("mean_f1_with_rationale", float("nan"))
        row["las_f1_note_only"] = l.get("mean_f1_note_only", float("nan"))
    if (d / "mechanism.json").exists():
        mm = json.loads((d / "mechanism.json").read_text())
        for kind in ("P1", "P2", "P2C", "NULL"):
            if kind in mm:
                row[f"M1_{kind}"] = mm[kind]["frac_positive"]
                row[f"M1_{kind}_median"] = mm[kind]["median_margin"]
                if "frac_positive_gold" in mm[kind]:
                    row[f"M1_{kind}_gold"] = mm[kind]["frac_positive_gold"]
    return row, per



def _cell(agg, key, dec):
    v = agg.get(key)
    if not v or v["mean"] != v["mean"]:
        return "—"
    if v["n_seeds"] > 1:
        return f"{v['mean']:.{dec}f} ± {v['sd']:.{dec}f}"
    return f"{v['mean']:.{dec}f}"


def emit_markdown(table, args):
    """The grouped tables WALKTHROUGH §5.3 carries, so no number is transcribed by hand."""
    names = [n for n in (args.order.split(",") if args.order else []) if n in table]
    names += [n for n in table if n not in names]
    for heading, cols in GROUPS:
        print(f"\n**{heading}.**\n")
        print("| student / arm | seeds | " + " | ".join(lab for _, lab, _ in cols) + " |")
        print("|---" * (len(cols) + 2) + "|")
        for n in names:
            agg = table[n]
            if not any(k in agg for k, _, _ in cols):
                continue
            ns = max((agg[k]["n_seeds"] for k, _, _ in cols if k in agg), default=0)
            print(f"| {n} | {ns} | " + " | ".join(_cell(agg, k, d) for k, _, d in cols) + " |")
    # gap-to-teacher recovered, the plan's preferred normalisation
    if args.teacher_f1:
        print(f"\n**Gap-to-teacher recovered on micro-F1** — (arm − base) / (teacher − base), teacher = {args.teacher_f1:.3f}.\n")
        print("| student | arm | micro-F1 | recovered |")
        print("|---|---|---|---|")
        for n in names:
            st, _, arm = n.partition("__")
            base = table.get(f"{st}__base", {}).get("micro_f1")
            cur = table[n].get("micro_f1")
            if not base or not cur or arm == "base":
                continue
            denom = args.teacher_f1 - base["mean"]
            if denom <= 0:
                continue
            print(f"| {st} | {arm} | {cur['mean']:.3f} | {(cur['mean'] - base['mean']) / denom:.2f} |")
    # paired tests
    ref = args.reference
    print(f"\n**Paired comparisons vs {ref}** — same 150 test notes, seed-averaged per note; "
          f"bootstrap 95% CI and Wilcoxon on the per-note differences.\n")
    print("| student / arm | metric | Δ | 95% CI | Wilcoxon p | n |")
    print("|---|---|---|---|---|---|")
    for n in names:
        for c in ("micro_f1", "P@15", "PSP@15", "bleu4_mean", "LAS"):
            t = table[n].get(f"{c}_vs_{ref}")
            if t:
                print(f"| {n} | {c} | {t['delta']:+.3f} | [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}] | {t['wilcoxon_p']:.2e} | {t['n_notes']} |")


def emit_compact(table, args):
    """One row per arm over the chosen columns plus the paired micro-F1 difference vs --reference (DT-001 §7)."""
    labels = {k: (lab, d) for _, cols in GROUPS for k, lab, d in cols}
    cols = args.compact.split(",")
    names = [n for n in (args.order.split(",") if args.order else []) if n in table]
    names += [n for n in table if n not in names]
    ref = args.reference
    print("| student / arm | seeds | " + " | ".join(labels.get(c, (c, 3))[0] for c in cols)
          + f" | Δ micro-F1 vs {ref} [95% CI] | Wilcoxon p |")
    print("|---" * (len(cols) + 4) + "|")
    for n in names:
        agg = table[n]
        ns = max((agg[k]["n_seeds"] for k in cols if k in agg), default=0)
        t = agg.get(f"micro_f1_vs_{ref}")
        d = f"{t['delta']:+.3f} [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]" if t else "—"
        pv = f"{t['wilcoxon_p']:.2g}" if t else "—"
        print(f"| {n} | {ns} | " + " | ".join(_cell(agg, c, labels.get(c, (c, 3))[1]) for c in cols) + f" | {d} | {pv} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--reference", default="vanilla", help="arm the paired tests compare against")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="", help="run-name suffix to read (e.g. _pilot); default reads untagged runs")
    ap.add_argument("--markdown", action="store_true", help="emit the paper-facing grouped tables for WALKTHROUGH §5.3")
    ap.add_argument("--teacher-f1", type=float, default=0.0, help="teacher micro-F1 on the same split; adds gap-to-teacher recovered")
    ap.add_argument("--order", default="", help="comma-separated run names, to fix row order in --markdown")
    ap.add_argument("--compact", default="", help="comma-separated columns: emit one row-per-arm table (the §7 ablation table) "
                    "with the paired micro-F1 difference vs --reference instead of the grouped tables")
    ap.add_argument("--student", default="", help="restrict to one student (e.g. Qwen3-4B)")
    args = ap.parse_args()
    runs = defaultdict(dict)                                  # (student, arm) -> seed -> (row, per)
    for d in sorted(Path(args.eval_dir).iterdir()):
        parts = d.name.split("__")
        if len(parts) != 3:
            continue
        m_ = re.match(r"s(\d+)(.*)", parts[2])
        if not m_ or (args.tag or "") != m_.group(2):
            continue                                              # only runs with the requested tag (default: none)
        student, arm, seed = parts[0], parts[1], int(m_.group(1))
        if args.student and student != args.student:
            continue
        r = load_run(d)
        if r:
            runs[(student, arm)][seed] = r
    table = {}
    for (student, arm), seeds in sorted(runs.items()):
        rows = [v[0] for v in seeds.values()]
        agg = {}
        for k in HEAD:
            vals = [r[k] for r in rows if k in r and r[k] == r[k]]
            if vals:
                agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n_seeds": len(vals)}
        table[f"{student}__{arm}"] = agg
    # paired tests vs the reference arm, per student
    for (student, arm), seeds in sorted(runs.items()):
        ref = runs.get((student, args.reference))
        if not ref or arm == args.reference:
            continue
        for k, pk in PAIRED.items():
            def seed_mean(group):
                arrs = [np.asarray(v[1][pk], float) for v in group.values() if pk in v[1]]
                return np.mean(arrs, 0) if arrs and len({len(x) for x in arrs}) == 1 else None
            a, b = seed_mean(ref), seed_mean(seeds)
            if a is None or b is None or len(a) != len(b):
                continue
            pb = paired_bootstrap(a, b)
            table[f"{student}__{arm}"][k + "_vs_" + args.reference] = {**pb, "wilcoxon_p": wilcoxon_p(a, b), "n_notes": len(a)}
    if args.compact:
        emit_compact(table, args)
        if args.out:
            Path(args.out).write_text(json.dumps(table, indent=1))
        return 0
    if args.markdown:
        emit_markdown(table, args)
        if args.out:
            Path(args.out).write_text(json.dumps(table, indent=1))
        return 0
    cols = ["micro_f1", "macro_f1", "P@15", "PSP@15", "tail_macro_f1", "LAS", "teacher_trace_ppl_median", "bleu4_mean", "M1_P1", "M1_P2C"]
    print(f"{'student / arm':32s} " + " ".join(f"{c:>12s}" for c in cols))
    for name, agg in table.items():
        cells = []
        for c in cols:
            v = agg.get(c)
            cells.append(f"{v['mean']:.3f}±{v['sd']:.3f}" if v else "—")
        print(f"{name:32s} " + " ".join(f"{x:>12s}" for x in cells))
        for c in ("micro_f1", "PSP@15", "LAS"):
            t = agg.get(c + "_vs_" + args.reference)
            if t:
                print(f"{'':32s}   {c} vs {args.reference}: Δ {t['delta']:+.3f} [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}] Wilcoxon p {t['wilcoxon_p']:.2e} (n {t['n_notes']})")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
