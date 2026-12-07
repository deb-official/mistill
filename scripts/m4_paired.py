"""Paired per-note M4 comparison between arms on the same notes (DT-001 §6).

read_knockin.py reports each arm's median over notes of its per-note mean knock-in recovery. That says whether an
arm's own top heads beat chance; it does not say whether one arm beats another, because notes vary far more than
arms do. This pairs the per-note means (the same definition as the readout: recovery = (knocked - corrupted) /
(all - corrupted), events above the range gate, mean per note) between two arms on their shared notes and reports
the median difference, the sign-test p and the Clopper-Pearson interval on the win rate. Same student only: the
random floor and the note-level scale differ by student.

  python scripts/m4_paired.py --artifacts artifacts --prefix M6- --k 40 --kind P2C \
      --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla__s1 [--markdown]
  --pooled: treat the listed pairs as seed-matched replicates and pool their note-pairs (the tier-1 convention).
  --m2: pair the read-side M2 lift instead (readside.json <kind>.groups.top_<kind>.per_note_lift, the paper's pooled M2
      line; notes are matched by position, as paper_numbers.py's m2_pool does).
  --cluster-notes: the note as the unit -- per note, average the listed pairs' differences, then a sign test and a
      Wilcoxon signed-rank test over the notes (W0.2: pooled note-pairs that share a note are not independent).
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_mech import cp_ci, sign_p  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.metrics import wilcoxon_p  # noqa: E402


def aligned_keys(nd: Path, other: Path):
    """Event ids of nd whose (kind, code, mention_index, char_index) also occur in the other cell's events.jsonl for
    the same note -- the decisions both tokenizers realize (S2-D's aligned subset). events.jsonl line i is event i."""
    f = other / nd.name / "events.jsonl"
    if not f.exists():
        return set()
    key = lambda e: (e["kind"], e["code"], e["mention_index"], e["char_index"])
    theirs = {key(json.loads(l)) for l in f.read_text().splitlines()}
    return {i for i, l in enumerate((nd / "events.jsonl").read_text().splitlines()) if key(json.loads(l)) in theirs}


def per_note(d: Path, kind: str, k: int, cfg: str, min_range: float, aligned: Path | None = None):
    out = {}
    for nd in sorted(p for p in d.iterdir() if (p / "pass2.done").exists()):
        keep = aligned_keys(nd, aligned) if aligned is not None else None
        recs = [json.loads(l) for l in (nd / "patch2.jsonl").read_text().splitlines()]
        ev, byk, kind_of = defaultdict(dict), defaultdict(dict), {}
        for r in recs:
            kind_of[r["event"]] = r["kind"]
            (byk[(r["event"], r["k"])] if "k" in r else ev[r["event"]])[r["config"]] = r["margin"] if "k" in r else r
        vals = []
        for i, cfgs in ev.items():
            if kind_of[i] != kind or "corr" not in cfgs:
                continue
            if keep is not None and i not in keep:
                continue
            corr, allm = cfgs["corr"]["margin"], cfgs["all"]["margin"]
            if (allm - corr) <= min_range:
                continue
            c = byk.get((i, k), {})
            if f"ki_{cfg}" in c:
                vals.append((c[f"ki_{cfg}"] - corr) / (allm - corr))
        if vals:
            out[nd.name] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--prefix", default="M6-")
    ap.add_argument("--pairs", required=True, help="A:B,A2:B2 -- each pair reports A − B (first minus second) on their shared notes")
    ap.add_argument("--kind", default="P2C")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--cfg", default="global")
    ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--aligned-with", default="", help="cell name under --artifacts (e.g. M6-Qwen3-4B__mech__s0): keep only events whose (kind, code, mention_index, char_index) that cell's events.jsonl also has for the note (S2-D aligned subset)")
    ap.add_argument("--m2", action="store_true", help="pair the M2 read-side lift (readside.json per_note_lift) instead of M4 recovery")
    ap.add_argument("--cluster-notes", action="store_true", help="note-clustered test: per-note mean of the listed pairs' differences, then sign and Wilcoxon over notes")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--group-map", default="", help="DT-004: JSON {question: group}; with --cluster-notes the interval resamples GROUPS (all their questions together)")
    ap.add_argument("--dump", default="", help="write {note: per-note mean} for each arm named in --pairs to this JSON and exit -- so arms measured on different hosts can be paired after the small file is copied, without moving the cells")
    ap.add_argument("--from-dumps", default="", help="comma-separated JSON files written by --dump; pairs are resolved from their contents instead of from --artifacts")
    args = ap.parse_args()
    root = Path(args.artifacts)
    dumps = {}
    for f in [x for x in args.from_dumps.split(",") if x]:
        dumps.update(json.loads(Path(f).read_text()))
    def arm_notes(a):
        if a in dumps:
            return dumps[a]
        if args.m2:
            j = json.loads((root / f"{args.prefix}{a}" / "readside.json").read_text())
            return {f"#{i:03d}": float(v) for i, v in enumerate(j[args.kind]["groups"][f"top_{args.kind}"]["per_note_lift"])}
        return per_note(root / f"{args.prefix}{a}", args.kind, args.k, args.cfg, args.min_range,
                        aligned=(root / args.aligned_with) if args.aligned_with else None)
    if args.dump:
        arms = sorted({x for pair in args.pairs.split(",") for x in pair.split(":")})
        Path(args.dump).write_text(json.dumps({a: arm_notes(a) for a in arms}))
        print(f"wrote {args.dump}: {', '.join(arms)} ({args.kind} ki@{args.k} {args.cfg})")
        return 0
    def boot_mean_ci(x, B=10000, seed=0):
        # bootstrap-over-notes 95% percentile interval of the MEAN paired difference (the pre-registered DT-003 A3 interval;
        # the median Δ, sign test and Clopper-Pearson win-rate interval beside it are unchanged)
        x = np.asarray(x, dtype=float)
        if len(x) == 0:
            return float("nan"), float("nan"), float("nan")
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(x), size=(B, len(x)))
        means = x[idx].mean(axis=1)
        return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    rows, pooled, by_note = [], [], defaultdict(list)
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        pa, pb = arm_notes(a), arm_notes(b)
        shared = sorted(set(pa) & set(pb))
        d = [pa[n] - pb[n] for n in shared]
        pooled += d
        for n, x in zip(shared, d):
            by_note[n].append(x)
        w = sum(1 for x in d if x > 0); l = sum(1 for x in d if x < 0)
        lo, hi = cp_ci(w, len(d))
        rows.append((f"{a} − {b}", len(shared), float(np.median(d)) if d else float("nan"), float(np.mean([pa[n] for n in shared])) if shared else float("nan"),
                     float(np.mean([pb[n] for n in shared])) if shared else float("nan"), w, l, sign_p(max(w, l), w + l), lo, hi, *boot_mean_ci(d)))
    if args.pooled and len(rows) > 1:
        w = sum(1 for x in pooled if x > 0); l = sum(1 for x in pooled if x < 0); lo, hi = cp_ci(w, len(pooled))
        rows.append((f"pooled ({len(rows)} pairs)", len(pooled), float(np.median(pooled)), float("nan"), float("nan"), w, l, sign_p(max(w, l), w + l), lo, hi, *boot_mean_ci(pooled)))
    gmap = json.loads(Path(args.group_map).read_text()) if args.group_map else None
    def boot_group_ci(vals_by_note, B=10000, seed=0):
        # DT-004: percentile 95 % interval of the mean over questions, resampling base-question GROUPS with replacement
        notes = list(vals_by_note); groups = sorted({gmap[n] for n in notes})
        members = {g: [vals_by_note[n] for n in notes if gmap[n] == g] for g in groups}
        rng = np.random.default_rng(seed); means = []
        for _ in range(B):
            pick = rng.integers(0, len(groups), size=len(groups))
            xs = [x for i in pick for x in members[groups[i]]]
            means.append(float(np.mean(xs)))
        return float(np.mean(list(vals_by_note.values()))), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(groups)
    for pair in args.pairs.split(","):
        a, b = pair.split(":"); pa, pb = arm_notes(a), arm_notes(b)
        print(f"  coverage {a} {len(pa)} / {b} {len(pb)} / joint {len(set(pa) & set(pb))} questions")
    if args.cluster_notes and by_note:
        cl = [float(np.mean(v)) for v in by_note.values()]
        w = sum(1 for x in cl if x > 0); l = sum(1 for x in cl if x < 0); lo, hi = cp_ci(w, len(cl))
        wp = wilcoxon_p(np.zeros(len(cl)), np.asarray(cl))
        ci = boot_mean_ci(cl) if gmap is None else boot_group_ci({n: float(np.mean(v)) for n, v in by_note.items()})[:3]
        ng = f"; {len({gmap[n] for n in by_note})} groups, group bootstrap" if gmap is not None else ""
        rows.append((f"note-clustered ({len(by_note)} notes{ng}, mean of the listed pairs available per note; Wilcoxon p {wp:.2g})",
                     len(cl), float(np.median(cl)), float("nan"), float("nan"), w, l, sign_p(max(w, l), w + l), lo, hi, *ci))
    if args.aligned_with:
        print(f"[aligned subset: events shared with {args.aligned_with}]")
    hdr = (f"M2 {args.kind} lift of the own top heads, paired per note by position (first − second)" if args.m2 else
           f"M4 {args.kind} ki@{args.k} {args.cfg}, paired per note (first − second)")
    if args.markdown:
        print(f"| {hdr} | notes | mean A / B | median Δ | mean Δ [95% bootstrap over notes] | higher / lower | sign p | 95% CI win rate |")
        print("|---|---|---|---|---|---|---|---|")
        for name, n, med, ma, mb, w, l, p, lo, hi, md, blo, bhi in rows:
            print(f"| {name} | {n} | {ma:.3f} / {mb:.3f} | {med:+.3f} | {md:+.3f} [{blo:+.3f}, {bhi:+.3f}] | {w} / {l} | {p:.2g} | [{lo:.2f}, {hi:.2f}] |")
    else:
        print(hdr)
        for name, n, med, ma, mb, w, l, p, lo, hi, md, blo, bhi in rows:
            print(f"  {name:48s} n {n:3d}  mean {ma:.3f} / {mb:.3f}  median Δ {med:+.3f}  mean Δ {md:+.3f} [{blo:+.3f}, {bhi:+.3f}]  higher {w} lower {l}  p {p:.2g}  CI [{lo:.2f}, {hi:.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
