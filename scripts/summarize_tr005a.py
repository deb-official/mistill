"""Aggregate a TR-005a run into the statistics its kill criteria were written on.

Two constraints shape every number here.

Trace non-determinism: the same example, same prompt hash, same seed, re-run, produced
a different reasoning trace and moved max gold_lift by 27x. So no statistic here is a
max over cells. Per example and phase we take the MEDIAN over heads that clear the
label_mass floor, and compare phases WITHIN an example (each example is its own
control), then count examples rather than pooling heads across them.

Head-level recurrence is the claim that actually matters. The paper does not need any
single trace to be reproducible; it needs the SAME heads to do the filtering across
traces. So we ask how often each head lands in an example's top-K by gold_lift, and
compare that against what random selection would give.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

FLOOR = 0.01
TOPK = 20


def binom_two_sided(k, n, p=0.5):
    """Exact two-sided binomial p-value; scipy is not in the cluster lockfile."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(n + 1)]
    return min(1.0, sum(x for x in pmf if x <= pmf[k] * (1 + 1e-9)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--topk", type=int, default=TOPK)
    args = ap.parse_args()
    run = Path(args.run_dir)

    per_ex, phases = {}, []
    for ex in sorted((run / "examples").iterdir()):
        if not (ex / "head_scores.jsonl").exists():
            continue
        rec = json.loads((ex / "record.json").read_text())
        rows = [json.loads(l) for l in (ex / "head_scores.jsonl").read_text().splitlines()]
        phases = phases or list(dict.fromkeys(r["phase"] for r in rows))
        byhp = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["label_mass"] >= args.floor:
                byhp[r["phase"]][(r["layer"], r["head"])].append(r)
        stats = {}
        for ph in phases:
            hd = byhp[ph]
            if not hd:
                stats[ph] = None
                continue
            lift = {k: sum(x["gold_lift"] for x in v) / len(v) for k, v in hd.items()}
            cont = {k: sum(x["contrast"] for x in v) / len(v) for k, v in hd.items()}
            top = sorted(lift, key=lift.get, reverse=True)[: args.topk]
            stats[ph] = {"n_heads": len(hd),
                         "median_lift": median(lift.values()),
                         "median_contrast": median(cont.values()),
                         "top": top}
        per_ex[ex.name] = {"rec": rec, "stats": stats}

    nodx = {k: v for k, v in per_ex.items() if v["rec"]["arm"] == "nodx"}
    full = {k: v for k, v in per_ex.items() if v["rec"]["arm"] == "full"}
    print(f"examples: {len(per_ex)}  (nodx {len(nodx)}, full {len(full)})  "
          f"floor label_mass>={args.floor}  top-K={args.topk}\n")

    for arm, group in (("nodx", nodx), ("full", full)):
        if not group:
            continue
        f1 = [v["rec"]["score"]["f1"] for v in group.values()]
        rc = [v["rec"]["score"]["recall"] for v in group.values()]
        pr = [v["rec"]["score"]["precision"] for v in group.values()]
        print(f"--- {arm} (n={len(group)}) task performance")
        print(f"    F1  median {median(f1):.3f}   range {min(f1):.2f}-{max(f1):.2f}")
        print(f"    P   median {median(pr):.3f}    R median {median(rc):.3f}")

    print(f"\n--- median gold_lift / contrast per phase (nodx, n={len(nodx)})")
    print(f"    {'phase':<7} {'median lift':>12} {'median contrast':>17} {'n heads':>9}")
    for ph in phases:
        v = [s["stats"][ph] for s in nodx.values() if s["stats"][ph]]
        if not v:
            continue
        print(f"    {ph:<7} {median(x['median_lift'] for x in v):12.2f} "
              f"{median(x['median_contrast'] for x in v):17.2f} "
              f"{median(x['n_heads'] for x in v):9.0f}")

    print(f"\n--- paired within-example tests (nodx, each example its own control)")
    for metric in ("median_lift", "median_contrast"):
        for a, b in (("early", "late"), ("early", "mid"), ("mid", "late")):
            pairs = [(s["stats"][a][metric], s["stats"][b][metric])
                     for s in nodx.values() if s["stats"][a] and s["stats"][b]]
            up = sum(1 for x, y in pairs if y > x)
            p = binom_two_sided(up, len(pairs))
            flag = "*" if p < 0.05 else " "
            print(f"    {metric:<16} {b}>{a}: {up:2d}/{len(pairs):2d}  p={p:.4f} {flag}")

    print(f"\n--- head recurrence: how often a head is top-{args.topk} for an example")
    for ph in phases:
        c = Counter()
        n = 0
        for s in nodx.values():
            if s["stats"][ph]:
                c.update(s["stats"][ph]["top"])
                n += 1
        if not n:
            continue
        pool = median(s["stats"][ph]["n_heads"] for s in nodx.values() if s["stats"][ph])
        exp = args.topk / pool * n
        print(f"    {ph}: {n} examples, ~{pool:.0f} eligible heads, "
              f"expected recurrence if random = {exp:.2f}")
        for head, k in c.most_common(6):
            print(f"      L{head[0]:2d}H{head[1]:2d}  in top-{args.topk} of {k:2d}/{n} "
                  f"examples  ({k/exp:5.1f}x chance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
