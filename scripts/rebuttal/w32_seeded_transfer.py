#!/usr/bin/env python3
"""W3.2 / Stage 6: does the edit sensitivity of the P2C margin (prefix_edit.py) transfer with MISTILL, with seeds
behind it? For each (MISTILL seed s, CoT-KD seed s) pair of student passes, the per-note mean edit effect
(m_ident - m_edit over the three edit variants neutral / unrelated / othercat, events matched across the two arms)
is compared paired per note; then the pairs are pooled with the NOTE as the cluster (the per-note mean of the
seed-pair differences -> sign test over notes + bootstrap-over-notes CI of the mean), so seeds do not count as
independent replicates. The same against the untrained base (one pass) and the per-event view are printed.

  python scripts/rebuttal/w32_seeded_transfer.py --root artifacts/REBUTTAL/W3.2 --student Qwen3-4B \
      --pairs mech:vanilla_bf16 mech_fp32:vanilla --base base [--out ...json]
Arm directories are <student>__<arm>__s<seed>; the base pass is one directory (--base).
"""
import argparse, glob, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from read_mech import sign_p  # noqa: E402

VARIANTS = ("neutral", "unrelated", "othercat")


def load(d: Path):
    """{(note, event, variant): effect} over ok records; None if the pass is not complete."""
    out = {}
    notes = [p for p in d.iterdir() if p.is_dir()]
    done = [p for p in notes if (p / "prefix_edit.done").exists()]
    if not done:
        return None, 0
    for nd in done:
        f = nd / "prefix_edit.jsonl"
        if not f.exists():
            continue
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("status") != "ok" or r["variant"] not in VARIANTS or "m_ident" not in r:
                continue
            out[(nd.name, r["event"], r["variant"])] = r["m_ident"] - r["m_edit"]
    return out, len(done)


def per_note(X, keys):
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(X[k])
    return {n: float(np.mean(v)) for n, v in by.items()}


def paired(A, B, label):
    keys = sorted(set(A) & set(B))
    if not keys:
        print(f"  {label}: no common events"); return None
    pa, pb = per_note(A, keys), per_note(B, keys)
    notes = sorted(pa)
    d = np.array([pa[n] - pb[n] for n in notes]); de = np.array([A[k] - B[k] for k in keys])
    w, l = int((d > 0).sum()), int((d < 0).sum()); we, le = int((de > 0).sum()), int((de < 0).sum())
    print(f"  {label}: notes {len(notes)} (events {len(keys)}): per-note Δ mean {d.mean():+.3f} median {np.median(d):+.3f}, "
          f"higher on {w}/{w + l} notes, sign p {sign_p(max(w, l), w + l):.2g} | per-event Δ median {np.median(de):+.3f}, "
          f"{we}/{we + le}, p {sign_p(max(we, le), we + le):.2g} | mean effect A {np.mean([pa[n] for n in notes]):+.3f} "
          f"B {np.mean([pb[n] for n in notes]):+.3f}")
    return {"notes": len(notes), "events": len(keys), "note_delta": {n: pa[n] - pb[n] for n in notes},
            "note_delta_mean": float(d.mean()), "note_delta_median": float(np.median(d)), "notes_higher": w, "notes_lower": l,
            "sign_p_notes": sign_p(max(w, l), w + l), "event_delta_median": float(np.median(de)), "events_higher": we,
            "events_lower": le, "sign_p_events": sign_p(max(we, le), we + le),
            "mean_effect_a": float(np.mean([pa[n] for n in notes])), "mean_effect_b": float(np.mean([pb[n] for n in notes]))}


def pooled(results, label, rng):
    """Cluster by note: the mean over seed pairs of each note's Δ, then sign test and bootstrap over notes."""
    by = defaultdict(list)
    for r in results:
        for n, v in r["note_delta"].items():
            by[n].append(v)
    notes = sorted(by); d = np.array([np.mean(by[n]) for n in notes])
    w, l = int((d > 0).sum()), int((d < 0).sum())
    boots = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  POOLED {label}: {len(results)} seed pairs, {len(notes)} notes: per-note Δ mean {d.mean():+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}] (bootstrap over notes), median {np.median(d):+.3f}, higher on {w}/{w + l} notes, "
          f"sign p {sign_p(max(w, l), w + l):.2g}; per-pair note-majorities "
          f"{[str(r['notes_higher']) + '/' + str(r['notes_higher'] + r['notes_lower']) for r in results]}")
    return {"pairs": len(results), "notes": len(notes), "delta_mean": float(d.mean()), "ci95": [float(lo), float(hi)],
            "delta_median": float(np.median(d)), "notes_higher": w, "notes_lower": l, "sign_p": sign_p(max(w, l), w + l)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="treated:control arm names, seeds matched by number")
    ap.add_argument("--base", default="base")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root); rng = np.random.default_rng(0)
    arms = {}
    for d in sorted(root.iterdir()):
        m = re.match(rf"^{re.escape(args.student)}__(.+)__s(\d+)$", d.name)
        if m and d.is_dir():
            X, n = load(d)
            if X:
                arms[(m.group(1), int(m.group(2)))] = X; print(f"loaded {d.name}: {n} notes, {len(X)} edit effects")
    base, nb = load(root / args.base) if (root / args.base).exists() else (None, 0)
    if base:
        print(f"loaded {args.base}: {nb} notes, {len(base)} edit effects")
    res = {}
    for pr in args.pairs:
        t, c = pr.split(":")
        seeds = sorted(s for (a, s) in arms if a == t and (c, s) in arms)
        print(f"\n== {t} − {c} ({args.student}), seeds {seeds}")
        rs = [r for s in seeds for r in [paired(arms[(t, s)], arms[(c, s)], f"seed {s}")] if r]
        res[pr] = {"per_seed": dict(zip(seeds, rs))}
        if rs:
            res[pr]["pooled"] = pooled(rs, pr, rng)
        if base:
            for arm in (t, c):
                ss = sorted(s for (a, s) in arms if a == arm)
                print(f"  -- {arm} − {args.base}:")
                rb = [r for s in ss for r in [paired(arms[(arm, s)], base, f"seed {s}")] if r]
                res[pr][f"{arm}_vs_base"] = {"per_seed": dict(zip(ss, rb))}
                if len(rb) > 1:
                    res[pr][f"{arm}_vs_base"]["pooled"] = pooled(rb, f"{arm} − {args.base}", rng)
    if args.out:
        def clean(o):
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items() if k != "note_delta"}
            return o
        Path(args.out).write_text(json.dumps(clean(res), indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
