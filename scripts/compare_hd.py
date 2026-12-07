"""Compare two HD runs -- the full-inventory characterization (HD-001) and its replication on
the retrieved shortlist (HD-002, DT-000 §0.0) -- from their readout JSONs. CPU, seconds.

What is compared, per phase (P1 / P2 / P2C):
  * the contrast rankings: Spearman over all heads, and top-k overlap (k = 8, 16, 40)
  * faithfulness: global-set necessity and knock-in bins (k = 3, 8, 16, 40, 100), side by side
  * read side: the top-P1 group's region share and lift, the P2C group's near-miss share
  * prose locus: category shares, median distance, the prose-time top-k overlap

Agreement is the rank-stability-across-conditions result the review asked for; disagreement
means the shortlist sets are the distillation targets and the difference is reported. Either
way the numbers go into WALKTHROUGH/DISTILLATION.md §5.1.
"""
import argparse, json
from pathlib import Path

import numpy as np

BINS = ("3", "8", "16", "40", "100")


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a)); r[order] = np.arange(1, len(a) + 1)
    return r


def spearman_from_rankings(rk_a, rk_b):
    pos_a = {h: i for i, h in enumerate(rk_a)}
    pos_b = {h: i for i, h in enumerate(rk_b)}
    heads = [h for h in rk_a if h in pos_b]
    if len(heads) < 3:
        return float("nan")
    return float(np.corrcoef(rankdata([pos_a[h] for h in heads]), rankdata([pos_b[h] for h in heads]))[0, 1])


def load(run, name):
    p = Path(run) / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="HD-001 run dir (readouts)")
    ap.add_argument("--b", required=True, help="HD-002 run dir (readouts)")
    ap.add_argument("--label-a", default="full inventory (HD-001)")
    ap.add_argument("--label-b", default="shortlist (HD-002)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = {"a": args.a, "b": args.b}

    # ---------------------------------------------------------------- rankings
    ha, hb = load(args.a, "head_sets_contrast.json"), load(args.b, "head_sets_contrast.json")
    print(f"== contrast rankings: {args.label_a} vs {args.label_b} ==")
    print(f"{'phase':6s} {'spearman':>9s} {'top8':>6s} {'top16':>6s} {'top40':>6s}  top-8 A | top-8 B")
    out["rankings"] = {}
    if ha and hb:
        for ph in ("P1", "P2", "P2C"):
            ra, rb = ha[ph]["ranking_contrast"], hb[ph]["ranking_contrast"]
            sp = spearman_from_rankings(ra, rb)
            ov = {k: len(set(ra[:k]) & set(rb[:k])) for k in (8, 16, 40)}
            out["rankings"][ph] = {"spearman": sp, "overlap": ov, "top8_a": ra[:8], "top8_b": rb[:8]}
            print(f"{ph:6s} {sp:9.3f} {ov[8]:6d} {ov[16]:6d} {ov[40]:6d}  {' '.join(ra[:8])} | {' '.join(rb[:8])}")
    else:
        print("  (head_sets_contrast.json missing on one side)")

    # ---------------------------------------------------------------- faithfulness
    fa, fb = load(args.a, "faithfulness2.json"), load(args.b, "faithfulness2.json")
    print(f"\n== faithfulness of the global sets (median share of the margin removed / restored) ==")
    out["faithfulness"] = {}
    if fa and fb:
        for ph in ("P1", "P2", "P2C"):
            if ph not in fa or ph not in fb:
                continue
            row = {}
            for test in ("necessity", "knockin"):
                cells = []
                for k in BINS:
                    va = fa[ph].get(test, {}).get(k, {}); vb = fb[ph].get(test, {}).get(k, {})
                    ga, gb = va.get("global", float("nan")), vb.get("global", float("nan"))
                    ra_, rb_ = va.get("random", float("nan")), vb.get("random", float("nan"))
                    cells.append(f"k={k}: {ga:.2f}/{gb:.2f} (rnd {ra_:.2f}/{rb_:.2f})")
                    row[f"{test}@{k}"] = {"a": ga, "b": gb, "random_a": ra_, "random_b": rb_}
                print(f"  {ph:4s} {test:10s} " + " | ".join(cells))
            out["faithfulness"][ph] = row
    else:
        print("  (faithfulness2.json missing on one side)")

    # ---------------------------------------------------------------- read side
    ra_, rb_ = load(args.a, "readside.json"), load(args.b, "readside.json")
    print(f"\n== read side ==")
    out["readside"] = {}
    if ra_ and rb_:
        def region(rs, ph, grp):
            g = rs.get(ph, {}).get("groups", {}).get(grp, {})
            sh = g.get("shares", {})
            reg = sum(sh.get(c, 0.0) for c in ("blk_self_line", "blk_same_category", "blk_same_chapter"))
            return reg, g.get("lift_median", float("nan")), sh.get("note", float("nan")), sh.get("trace_sibling", float("nan"))
        for ph, grp in (("P1", "top_P1"), ("P2C", "top_P2C")):
            a = region(ra_, ph, grp); b = region(rb_, ph, grp)
            out["readside"][ph] = {"region_a": a[0], "region_b": b[0], "lift_a": a[1], "lift_b": b[1], "note_a": a[2], "note_b": b[2], "near_miss_a": a[3], "near_miss_b": b[3]}
            print(f"  {ph:4s} {grp}: region share {a[0]:.3f}/{b[0]:.3f}  lift {a[1]:.2f}/{b[1]:.2f}  note {a[2]:.3f}/{b[2]:.3f}  near-miss mentions {a[3]:.3f}/{b[3]:.3f}")
    else:
        print("  (readside.json missing on one side)")

    # ---------------------------------------------------------------- locus
    la, lb = load(args.a, "locus.json"), load(args.b, "locus.json")
    sa, sb = load(args.a, "head_sets_locus.json"), load(args.b, "head_sets_locus.json")
    print(f"\n== prose locus ==")
    out["locus"] = {}
    if la and lb:
        ca, cb = la["categories"]["all"], lb["categories"]["all"]
        for key in ("at_q", "window", "inherited", "probe_fail", "d_median"):
            out["locus"][key] = {"a": ca.get(key), "b": cb.get(key)}
        print("  " + "  ".join(f"{k} {ca.get(k, float('nan')):.2f}/{cb.get(k, float('nan')):.2f}" for k in ("at_q", "window", "inherited", "probe_fail")) + f"  d_median {ca.get('d_median')}/{cb.get('d_median')}")
    if sa and sb:
        pa, pb = sa["P1_locus"]["ranking_contrast"], sb["P1_locus"]["ranking_contrast"]
        sp = spearman_from_rankings(pa, pb); ov = {k: len(set(pa[:k]) & set(pb[:k])) for k in (8, 16, 40)}
        out["locus"]["prose_time_ranking"] = {"spearman": sp, "overlap": ov, "top8_a": pa[:8], "top8_b": pb[:8]}
        print(f"  prose-time set: spearman {sp:.3f}, overlap top-8 {ov[8]} top-16 {ov[16]} top-40 {ov[40]}; A {' '.join(pa[:8])} | B {' '.join(pb[:8])}")
    if not (la and lb) and not (sa and sb):
        print("  (locus readouts missing on one side)")

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, default=float))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
