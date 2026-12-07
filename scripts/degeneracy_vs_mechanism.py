"""Does the attention signal track whether the model was actually filtering?

`gold_lift` has never been validated. It could be measuring genuine Phase-1 filtering,
or it could be an artifact that any forward pass over a label block produces. TR-005b
supplies the control by accident: the exhaustiveness instruction tipped some generations
into enumerating the ICD hierarchy from memory instead of filtering the candidate list,
and degeneracy varies across examples.

That gives a within-run contrast the experiment was never designed to provide:

  if gold_lift is high on clean examples and collapses on enumerating ones
     -> the metric tracks filtering, and criteria 2-3 rest on something real
  if gold_lift is flat across both
     -> the metric is an artifact and must be redesigned before any re-run

Degeneracy is recomputed here rather than read from the record: the guard was added to
the runner after TR-005b had already started, so its records predate the field.
"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
from statistics import median

FLOOR = 0.01


def degeneracy(pred, n_gen, cap=16384):
    mono = 0.0
    if len(pred) > 1:
        mono = sum(1 for i in range(len(pred) - 1) if pred[i] < pred[i + 1]) / (len(pred) - 1)
    enumerating = len(pred) >= 10 and mono > 0.9
    return {"monotone": mono, "n_pred": len(pred), "hit_cap": n_gen >= cap,
            "degenerate": bool(enumerating or len(pred) > 50 or n_gen >= cap)}


def ranksum_p(a, b):
    """Two-sided Mann-Whitney U via normal approximation; scipy is not on the cluster."""
    if not a or not b:
        return float("nan")
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i = {}, 0
    vals = [v for v, _ in allv]
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    ra = sum(ranks[k] for k, (_, g) in enumerate(allv) if g == 0)
    na, nb = len(a), len(b)
    u = ra - na * (na + 1) / 2
    mu = na * nb / 2
    sd = math.sqrt(na * nb * (na + nb + 1) / 12)
    if sd == 0:
        return float("nan")
    z = (u - mu) / sd
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--floor", type=float, default=FLOOR)
    args = ap.parse_args()
    run = Path(args.run_dir)

    rows = []
    for ex in sorted((run / "examples").iterdir()):
        if not (ex / "head_scores.jsonl").exists():
            continue
        r = json.loads((ex / "record.json").read_text())
        if r["arm"] != "nodx":
            continue
        d = r.get("degeneracy") or degeneracy(r["pred"], r["n_gen_tokens"])
        hs = [json.loads(l) for l in (ex / "head_scores.jsonl").read_text().splitlines()]
        by = defaultdict(list)
        for x in hs:
            if x["label_mass"] >= args.floor:
                by[x["phase"]].append(x)
        # The median head is the wrong statistic for a claim about SPECIFIC heads:
        # CoarseScore selects a few, so a null in the middle of ~2,500 heads says
        # nothing about the tail the paper is actually about. Report the tail too.
        def tail(v, q):
            xs = sorted(y["gold_lift"] for y in v)
            return xs[min(int(q * len(xs)), len(xs) - 1)]
        stat = {ph: {"lift": median(y["gold_lift"] for y in v),
                     "contrast": median(y["contrast"] for y in v),
                     "p90": tail(v, 0.90), "p99": tail(v, 0.99),
                     "n_gt2": sum(1 for y in v if y["gold_lift"] > 2),
                     "n_gt10": sum(1 for y in v if y["gold_lift"] > 10),
                     "n": len(v)}
                for ph, v in by.items() if v}
        rows.append({"id": ex.name, "d": d, "s": stat,
                     "f1": r["score"]["f1"], "valid": r.get("answer_valid", True),
                     "gen": r["n_gen_tokens"]})

    phases = ["early", "mid", "late"]
    clean = [r for r in rows if not r["d"]["degenerate"]]
    degen = [r for r in rows if r["d"]["degenerate"]]
    print(f"nodx examples: {len(rows)}  clean {len(clean)}  degenerate {len(degen)}\n")
    print(f"{'example':<18}{'gen tok':>8}{'n_pred':>7}{'mono':>6}{'F1':>6}{'deg':>5}"
          + "".join(f"{p[:4]+' lift':>11}" for p in phases))
    for r in sorted(rows, key=lambda x: x["d"]["degenerate"]):
        print(f"{r['id']:<18}{r['gen']:>8,}{r['d']['n_pred']:>7}"
              f"{r['d']['monotone']:>6.2f}{r['f1']:>6.2f}"
              f"{'YES' if r['d']['degenerate'] else '-':>5}"
              + "".join(f"{r['s'].get(p, {}).get('lift', float('nan')):>11.2f}"
                        for p in phases))

    print(f"\n{'':<12}{'clean median':>14}{'degen median':>14}{'rank-sum p':>12}")
    for metric in ("lift", "contrast", "p90", "p99", "n_gt2", "n_gt10"):
        for p in phases:
            a = [r["s"][p][metric] for r in clean if p in r["s"]]
            b = [r["s"][p][metric] for r in degen if p in r["s"]]
            if not a or not b:
                continue
            print(f"{metric[:8]+'/'+p:<12}{median(a):>14.2f}{median(b):>14.2f}"
                  f"{ranksum_p(a, b):>12.4f}")

    # If the metric were an artifact of the forward pass, it would not care how many
    # heads look at labels either -- report that too.
    for p in phases:
        a = [r["s"][p]["n"] for r in clean if p in r["s"]]
        b = [r["s"][p]["n"] for r in degen if p in r["s"]]
        if a and b:
            print(f"{'n_heads/'+p:<12}{median(a):>14.0f}{median(b):>14.0f}"
                  f"{ranksum_p(a, b):>12.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
