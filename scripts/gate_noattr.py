"""Equivalence gate for knockin_bins.py --no-attr (DT-001 §6): the same notes run with and without pass 1
must give the same margins for every config the M4 table reads.

Compares patch2.jsonl per note between a pass-1 cell (M4-<arm>, DT-000) and a --no-attr cell (M4na-<arm>):
for each event and each shared config (clean, corr, all, nec_/ki_ x global/random/bottom, every k) the
absolute margin difference. Notes whose donor differs between the two runs (the wrap-around note) are
reported separately -- their knock-in rows are a different measurement, their necessity rows are not.
The `local` configs and exact2.npz exist only in the pass-1 cell and are not compared.

  python scripts/gate_noattr.py --a artifacts/M4-Qwen3-4B__vanilla__s0 --b artifacts/M4na-Qwen3-4B__vanilla__s0
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def load(d):
    out = {}
    for nd in sorted(p for p in d.iterdir() if (p / "pass2.done").exists()):
        recs = [json.loads(l) for l in (nd / "patch2.jsonl").read_text().splitlines()]
        meta = json.loads((nd / "meta2.json").read_text())
        out[nd.name] = (meta["donor"], {(r["event"], r["config"], r.get("k")): r.get("margin") for r in recs})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="pass-1 cell (M4-<arm>)")
    ap.add_argument("--b", required=True, help="--no-attr cell (M4na-<arm>)")
    ap.add_argument("--tol", type=float, default=2e-2, help="raw-margin tolerance (nats); only meaningful on the same hardware")
    ap.add_argument("--ro-tol", type=float, default=0.02, help="tolerance on the readout-level knock-in recoveries (fractions of the clean decision)")
    args = ap.parse_args()
    A, B = load(Path(args.a)), load(Path(args.b))
    shared = sorted(set(A) & set(B))
    print(f"notes: pass-1 {len(A)}, no-attr {len(B)}, shared {len(shared)}")
    same_donor, diff_donor = [], []
    for n in shared:
        (same_donor if A[n][0] == B[n][0] else diff_donor).append(n)
    print(f"same donor {len(same_donor)}, different donor {len(diff_donor)} ({', '.join(diff_donor) or '-'})")
    worst = {}
    for group, notes, cfgs in (("necessity (all notes)", shared, ("clean", "nec_")), ("knock-in (same-donor notes)", same_donor, ("corr", "all", "ki_"))):
        diffs, missing = [], 0
        for n in notes:
            ra, rb = A[n][1], B[n][1]
            for key, ma in ra.items():
                cfg = key[1]
                if "local" in cfg or not any(cfg.startswith(c) for c in cfgs) or ma is None:
                    continue
                mb = rb.get(key)
                if mb is None:
                    missing += 1; continue
                d = abs(ma - mb); diffs.append(d)
                if d > worst.get(cfg, (0,))[0]:
                    worst[cfg] = (d, n, key)
        diffs = np.array(diffs)
        if diffs.size:
            print(f"{group}: {diffs.size} rows compared, {missing} missing in no-attr; |Δ| median {np.median(diffs):.2e}, "
                  f"p99 {np.percentile(diffs, 99):.2e}, max {diffs.max():.2e}; rows over {args.tol}: {(diffs > args.tol).sum()}")
        else:
            print(f"{group}: nothing to compare")
    if worst:
        print("worst per config:")
        for cfg, (d, n, key) in sorted(worst.items(), key=lambda kv: -kv[1][0])[:8]:
            print(f"  {cfg:12s} {d:.3e}  {n} event {key[0]} k {key[2]}")
    # The raw-margin comparison is only meaningful on the same hardware and build: bf16 forwards drift between
    # boxes (the equivalence gate of 2026-09-22 ran DT-000's GH200 cell against an H100, and the UNPATCHED clean
    # margin itself moved by a median 0.045 nats). So the noise floor is the clean margin's own drift, and the
    # verdict is made on what the M4 table reads: the readout-level knock-in recoveries and necessities.
    clean = []
    for n in shared:
        ra, rb = A[n][1], B[n][1]
        for key, ma in ra.items():
            if key[1] == "clean" and ma is not None and rb.get(key) is not None:
                clean.append(abs(ma - rb[key]))
    clean = np.array(clean)
    if clean.size:
        print(f"noise floor -- unpatched clean margin, same note/event: |Δ| median {np.median(clean):.3f}, "
              f"p90 {np.percentile(clean, 90):.3f}, max {clean.max():.3f} nats over {clean.size} events")
    fa, fb = Path(args.a) / "faithfulness2.json", Path(args.b) / "faithfulness2.json"
    worst_ro = 0.0
    if fa.exists() and fb.exists():
        ja, jb = json.loads(fa.read_text()), json.loads(fb.read_text())
        print("readout-level (what read_m4.py reports), pass-1 vs no-attr:")
        for kd in ("P1", "P2", "P2C"):
            if kd not in ja or kd not in jb:
                continue
            for k in ("8", "40"):
                for cfg in ("global", "random", "bottom"):
                    x, y = ja[kd]["knockin"][k].get(cfg), jb[kd]["knockin"][k].get(cfg)
                    if x is None or y is None:
                        continue
                    if cfg != "bottom":                     # the table reads global and random; bottom is printed
                        worst_ro = max(worst_ro, abs(x - y))
                    print(f"  {kd:3s} ki@{k:<3s} {cfg:7s} {x:+.3f} vs {y:+.3f}  Δ {y - x:+.3f}")
            x, y = ja[kd]["necessity"]["40"]["global"], jb[kd]["necessity"]["40"]["global"]
            print(f"  {kd:3s} nec@40 global  {x:+.3f} vs {y:+.3f}  Δ {y - x:+.3f} (unnormalised nats; moves with the clean margin)")
        ok = worst_ro <= args.ro_tol
        print(f"GATE {'PASS' if ok else 'FAIL'}: largest readout-level global / random knock-in difference {worst_ro:.3f} (tolerance {args.ro_tol})")
        return 0 if ok else 1
    ok = all(v[0] <= args.tol for v in worst.values())
    print("GATE", "PASS" if ok else "FAIL", "(raw margins only; no faithfulness2.json to compare)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
