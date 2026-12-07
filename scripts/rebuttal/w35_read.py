#!/usr/bin/env python3
"""W3.5: own-heads knock-in on the student's OWN traces (M6own-<arm>) vs the teacher-forced cell (M6-<arm>) on the same
notes, per arm; then MISTILL − CoT-KD on own traces per seed pair and pooled note-clustered. Per-note recovery as in
m4_paired.py (ki_<cfg> at bin k, events with range > min_range). Random floors from each cell's faithfulness2.json.

  python scripts/rebuttal/w35_read.py --artifacts $A --arms Qwen3-4B__mech__s0 ... --pairs mech:vanilla_bf16 mech_fp32:vanilla [--out ...]
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m4_paired import per_note  # noqa: E402
from read_mech import sign_p  # noqa: E402


def floors(d: Path, kind="P2C"):
    f = d / "faithfulness2.json"
    if not f.exists():
        return {}
    j = json.load(open(f))[kind]["knockin"]
    return {int(k): (v["global"], v["random"]) for k, v in j.items()}


def tf_dir(A: Path, arm: str):
    return A / ("M6-Qwen3-4B__base" if arm.startswith("Qwen3-4B__base") else "M6-SmolLM3-3B__base" if arm.startswith("SmolLM3-3B__base") else f"M6-{arm}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="treated:control arm stems, seeds matched (e.g. mech:vanilla_bf16)")
    ap.add_argument("--kind", default="P2C")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    A = Path(args.artifacts); res = {"arms": {}, "pairs": {}}; own = {}
    print(f"{'arm':34s} {'n_own':>5s} {'ki@40 own (rand)':>18s} {'ki@40 TF same notes':>20s} {'own−TF (notes↑)':>16s} {'ki@8 own (rand)':>17s} {'ki@8 TF':>8s}")
    for arm in args.arms:
        d = A / f"M6own-{arm}"
        if not d.exists() or not list(d.glob("*/pass2.done")):
            print(f"{arm:34s} (no own cell)"); continue
        row = {}
        for k in (40, 8):
            o = per_note(d, args.kind, k, "global", 1.0); t = per_note(tf_dir(A, arm), args.kind, k, "global", 1.0) if tf_dir(A, arm).exists() else {}
            shared = sorted(set(o) & set(t)); fo = floors(d, args.kind).get(k, (None, None)); ft = floors(tf_dir(A, arm), args.kind).get(k, (None, None))
            dlt = np.array([o[n] - t[n] for n in shared]) if shared else np.array([])
            w, l = int((dlt > 0).sum()), int((dlt < 0).sum())
            row[k] = {"n_own": len(o), "own_mean": float(np.mean(list(o.values()))) if o else None, "own_random": fo[1], "own_global_f2": fo[0],
                      "tf_same_notes_mean": float(np.mean([t[n] for n in shared])) if shared else None, "tf_random": ft[1], "n_shared": len(shared),
                      "delta_mean": float(dlt.mean()) if len(dlt) else None, "higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l) if w + l else None}
            own[(arm, k)] = o
        r40, r8 = row[40], row[8]
        print(f"{arm:34s} {r40['n_own']:5d} {r40['own_mean'] if r40['own_mean'] is not None else float('nan'):8.3f} ({(r40['own_random'] or 0):.3f})"
              f" {(r40['tf_same_notes_mean'] if r40['tf_same_notes_mean'] is not None else float('nan')):9.3f} ({(r40['tf_random'] or 0):.3f})"
              f" {(r40['delta_mean'] if r40['delta_mean'] is not None else float('nan')):+8.3f} ({r40['higher']}/{r40['higher'] + r40['lower']})"
              f" {(r8['own_mean'] if r8['own_mean'] is not None else float('nan')):8.3f} ({(r8['own_random'] or 0):.3f}) {(r8['tf_same_notes_mean'] if r8['tf_same_notes_mean'] is not None else float('nan')):8.3f}")
        res["arms"][arm] = row
    for pr in args.pairs:
        t, c = pr.split(":")
        for k in (40, 8):
            seeds = sorted({re.search(r"__s(\d+)$", a).group(1) for a in args.arms if re.match(rf"^[^_]+(?:-[^_]+)*__{re.escape(t)}__s\d+$", a)})
            per_seed = {}; pooled = defaultdict(list)
            for s in seeds:
                ta = next((a for a in args.arms if a.endswith(f"__{t}__s{s}")), None); ca = next((a for a in args.arms if a.endswith(f"__{c}__s{s}")), None)
                if not ta or not ca or (ta, k) not in own or (ca, k) not in own: continue
                o1, o2 = own[(ta, k)], own[(ca, k)]; shared = sorted(set(o1) & set(o2))
                d = np.array([o1[n] - o2[n] for n in shared]); w, l = int((d > 0).sum()), int((d < 0).sum())
                per_seed[s] = {"n": len(shared), "delta_mean": float(d.mean()) if len(d) else None, "higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l) if w + l else None}
                for n in shared: pooled[n].append(o1[n] - o2[n])
                print(f"  own traces, {t} − {c} seed {s}, ki@{k}: n {len(shared)} notes, Δ mean {d.mean() if len(d) else float('nan'):+.3f}, higher {w}/{w + l}, sign p {per_seed[s]['sign_p']}")
            if pooled:
                dm = np.array([np.mean(v) for v in pooled.values()]); w, l = int((dm > 0).sum()), int((dm < 0).sum())
                rng = np.random.default_rng(0); boots = [rng.choice(dm, len(dm)).mean() for _ in range(5000)]; lo, hi = np.percentile(boots, [2.5, 97.5])
                print(f"  POOLED {t} − {c} ki@{k}: {len(per_seed)} seed pairs, {len(dm)} notes, Δ mean {dm.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], higher {w}/{w + l}, sign p {sign_p(max(w, l), w + l):.2g}")
                res["pairs"][f"{pr}@{k}"] = {"per_seed": per_seed, "pooled": {"notes": len(dm), "delta_mean": float(dm.mean()), "ci": [float(lo), float(hi)], "higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l)}}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
