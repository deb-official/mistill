"""Paired, per-note comparison of two (or more) DT-001 arms on the same evaluation notes.

Written for the pilot-size stock-take (PLAN/DT-001 §2.2 gate 5, LOGBOOK 2026-09-20): the
aggregate micro-F1 of two arms trained on 100 notes differs by less than the seed noise, so the
only defensible comparison is paired over the notes both arms answered, and pooled over seeds.

For each arm directory (artifacts/DT-001/eval/<run>/) it reads predictions.jsonl and margins.jsonl:

  * breakdown  -- micro-F1, micro-F1 on valid answers only, valid / hit-cap rate, the nodx / full
                  split (94 of the 100 val notes strip the discharge diagnosis; every cap hit is
                  there), mean generated tokens, predicted codes per note
  * paired     -- A vs B on the same notes: per-note F1 wins / losses / ties with the exact
                  two-sided sign test, mean per-note difference; the same on the notes both arms
                  completed; and per phase (P1 / P2 / P2C) the per-note fraction of positive
                  teacher-event margins (M1), paired the same way
  * pooled     -- the paired test over several (A_seed, B_seed) pairs at once, note-pairs pooled
                  (--pairs A1:B1,A2:B2,...), which is what the three-seed claim rule uses
  * clustered  -- the same pairs with the NOTE as the unit: the matched seed-pair differences are averaged within each
                  note, then mean / bootstrap CI over notes / higher-lower-tie counts / exact sign test over notes
                  (DT-003 A0.5(b), the inference-grade form of `pooled`; --json writes the summary)

  python scripts/pilot_compare.py breakdown <dir>...
  python scripts/pilot_compare.py paired <dirA> <dirB>
  python scripts/pilot_compare.py pooled --pairs <A1>:<B1>,<A2>:<B2>,...
  python scripts/pilot_compare.py m2 <M2val-dir>... --ref <M2val-dir>     # region lift, paired per note

No note text is read or printed (MIMIC DUA): example ids, codes and statistics only.
"""
from __future__ import annotations

import argparse, json, os, sys
from math import comb


def sign_p(k: int, n: int) -> float:
    """Exact two-sided sign test: P(at most min(k, n-k) successes) * 2 under Binomial(n, 1/2)."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n)


def f1_of(r) -> float:
    g, p = set(r["gold"]), set(r["pred"])
    if not g or not p:
        return 0.0
    tp = len(g & p)
    return 2 * tp / (len(p) + len(g))


def micro(rows) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for r in rows:
        g, p = set(r["gold"]), set(r["pred"])
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), pr, rc


def load_preds(d: str) -> dict:
    return {r["example_id"]: r for r in map(json.loads, open(os.path.join(d, "predictions.jsonl")))}


def load_margins(d: str) -> dict:
    f = os.path.join(d, "margins.jsonl")
    return {r["example_id"]: r for r in map(json.loads, open(f))} if os.path.exists(f) else {}


def name(d: str) -> str:
    return os.path.basename(d.rstrip("/")).replace("Qwen3-4B__", "").replace("SmolLM3-3B__", "")


def breakdown(dirs):
    for d in dirs:
        rows = list(load_preds(d).values())
        valid = [r for r in rows if r["answer_valid"]]
        parts = [f"{name(d):28s} n {len(rows):3d}  F1 {micro(rows)[0]:.4f}",
                 f"valid {len(valid) / len(rows):.2f}  F1|valid {micro(valid)[0]:.4f} (P {micro(valid)[1]:.3f} R {micro(valid)[2]:.3f})"]
        for v in ("nodx", "full"):
            rr = [r for r in rows if r["example_id"].endswith(v)]
            if rr:
                parts.append(f"{v} n{len(rr)} cap {sum(r['hit_cap'] for r in rr) / len(rr):.2f} F1 {micro(rr)[0]:.3f} gen {sum(r['n_gen_tokens'] for r in rr) / len(rr):.0f}")
        parts.append(f"codes/note {sum(len(r['pred']) for r in rows) / len(rows):.1f}")
        print("  |  ".join(parts))


def paired_pairs(pairs):
    """pairs: list of (dirA, dirB). Returns pooled per-note diffs for F1 and for M1 by phase."""
    f1d, f1d_valid, m1 = [], [], {"P1": [], "P2": [], "P2C": []}
    for A, B in pairs:
        a, b = load_preds(A), load_preds(B)
        ma, mb = load_margins(A), load_margins(B)
        for i in sorted(set(a) & set(b)):
            fa, fb = f1_of(a[i]), f1_of(b[i])
            f1d.append(fa - fb)
            if a[i]["answer_valid"] and b[i]["answer_valid"]:
                f1d_valid.append(fa - fb)
            if i in ma and i in mb:
                for ph in m1:
                    xa, xb = ma[i]["margins"].get(ph, []), mb[i]["margins"].get(ph, [])
                    if xa and xb:
                        m1[ph].append(sum(m > 0 for m in xa) / len(xa) - sum(m > 0 for m in xb) / len(xb))
    return f1d, f1d_valid, m1


def report(label, diffs):
    w = sum(d > 0 for d in diffs); l = sum(d < 0 for d in diffs); t = len(diffs) - w - l
    mean = sum(diffs) / len(diffs) if diffs else float("nan")
    print(f"  {label:34s} n {len(diffs):4d}  A>B {w:4d}  A<B {l:4d}  ties {t:4d}  sign p {sign_p(w, w + l):.4f}  mean A−B {mean:+.4f}")


def paired(pairs):
    for A, B in pairs:
        print(f"A = {name(A)}   B = {name(B)}")
    f1d, f1v, m1 = paired_pairs(pairs)
    report("task: per-note F1", f1d)
    report("task: per-note F1, both valid", f1v)
    for ph in ("P1", "P2", "P2C"):
        report(f"M1 {ph}: per-note frac(margin>0)", m1[ph])


def clustered(pairs, n_boot=10000, seed=0):
    """The note-clustered version of `pooled` (DT-003 A0.5(b), 2026-10-17): for each metric the matched seed-pair differences are
    averaged WITHIN each note first, so the note is the unit -- then the mean per-note difference with a percentile bootstrap
    95% CI over notes, higher / lower / tie counts over notes and the exact two-sided sign test over notes. Returns
    {metric: {...}} and prints it. A note enters a metric only through the seed pairs that both cover it."""
    import random
    per = {"task": {}, "task_valid": {}, "P1": {}, "P2": {}, "P2C": {}}
    for A, B in pairs:
        a, b = load_preds(A), load_preds(B)
        ma, mb = load_margins(A), load_margins(B)
        for i in sorted(set(a) & set(b)):
            fa, fb = f1_of(a[i]), f1_of(b[i])
            per["task"].setdefault(i, []).append(fa - fb)
            if a[i]["answer_valid"] and b[i]["answer_valid"]:
                per["task_valid"].setdefault(i, []).append(fa - fb)
            if i in ma and i in mb:
                for ph in ("P1", "P2", "P2C"):
                    xa, xb = ma[i]["margins"].get(ph, []), mb[i]["margins"].get(ph, [])
                    if xa and xb:
                        per[ph].setdefault(i, []).append(sum(m > 0 for m in xa) / len(xa) - sum(m > 0 for m in xb) / len(xb))
    out = {}
    rng = random.Random(seed)
    for met, d in per.items():
        vals = [sum(v) / len(v) for v in d.values()]
        n = len(vals)
        if n == 0:
            continue
        w = sum(v > 0 for v in vals); l = sum(v < 0 for v in vals); t = n - w - l
        mean = sum(vals) / n
        boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
        out[met] = {"n_notes": n, "n_pairs": sum(len(v) for v in d.values()), "mean": mean, "ci_lo": lo, "ci_hi": hi,
                    "higher": w, "lower": l, "ties": t, "sign_p": sign_p(w, w + l), "n_boot": n_boot}
        print(f"  {met:12s} notes {n:4d} (pairs {out[met]['n_pairs']:4d})  mean A−B {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]  higher {w:3d}  lower {l:3d}  ties {t:3d}  sign p {out[met]['sign_p']:.4f}")
    return out


def m2(dirs, ref=None):
    """M2 region lift from read_readout.py's readside.json (one per M2val-<arm>/ dir): per kind the
    median lift of the top group and of the random group, top > random note count, and -- when
    --ref is given -- the paired per-note comparison of each arm's top-group lift against the
    reference arm's on the same notes (same manifest order, same 100 val notes)."""
    J = {d: json.load(open(os.path.join(d, "readside.json"))) for d in dirs}
    R = json.load(open(os.path.join(ref, "readside.json"))) if ref else None
    for kd in ("P1", "P2", "P2C"):
        print(f"== {kd}")
        for d in dirs:
            g = J[d][kd]["groups"]; top = g[f"top_{kd}"]; rnd = g["random"]
            w, n = g["lift_top_gt_random"]
            line = (f"  {name(d).replace('M2val-', ''):28s} top lift {top['lift_median']:.2f}  random {rnd['lift_median']:.2f}  "
                    f"top>random {w}/{n}  n_eff {top['neff_median']:.0f}")
            if R is not None and ref != d:
                a, b = top["per_note_lift"], R[kd]["groups"][f"top_{kd}"]["per_note_lift"]
                if len(a) == len(b):
                    diffs = [x - y for x, y in zip(a, b)]
                    wi = sum(x > 0 for x in diffs); li = sum(x < 0 for x in diffs)
                    line += f"  | vs {name(ref).replace('M2val-', '')}: higher {wi} lower {li} p {sign_p(wi, wi + li):.4f} median Δ {sorted(diffs)[len(diffs) // 2]:+.3f}"
            print(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("breakdown"); b.add_argument("dirs", nargs="+")
    p = sub.add_parser("paired"); p.add_argument("A"); p.add_argument("B")
    q = sub.add_parser("pooled"); q.add_argument("--pairs", required=True, help="A1:B1,A2:B2,...")
    c = sub.add_parser("clustered"); c.add_argument("--pairs", required=True, help="A1:B1,A2:B2,... (note-clustered: seed-pair differences averaged within each note)")
    c.add_argument("--json", default="", help="write the per-metric summary here")
    m = sub.add_parser("m2"); m.add_argument("dirs", nargs="+"); m.add_argument("--ref", default=None, help="arm dir to pair each other arm against")
    args = ap.parse_args()
    if args.cmd == "breakdown":
        breakdown(args.dirs)
    elif args.cmd == "paired":
        paired([(args.A, args.B)])
    elif args.cmd == "m2":
        m2(args.dirs, args.ref)
    elif args.cmd == "clustered":
        pairs = [tuple(x.split(":")) for x in args.pairs.split(",")]
        for A, B in pairs:
            print(f"A = {name(A)}   B = {name(B)}")
        res = clustered(pairs)
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"pairs": [[name(A), name(B)] for A, B in pairs], "metrics": res}, f, indent=1)
            print(f"wrote {args.json}")
    else:
        paired([tuple(x.split(":")) for x in args.pairs.split(",")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
