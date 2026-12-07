#!/usr/bin/env python3
"""DT-003 A0.5(d): the both-gates intersection for seed-matched pairs of own-heads knock-in cells, with raw margins.

`m4_paired.py` applies the range gate (all-heads knock-in minus corrupted margin > --min-range nats) per ARM, so a pair's
per-note means can rest on different events in the two arms. This reader keeps, per note, only the events -- aligned by INDEX across the two cells' identical events.jsonl (line i = event i; the
(kind, code, mention_index, char_index) key is not unique within a note, so key alignment would drop repeats) -- whose range
passes the gate in BOTH arms, and reports beside the normalized recovery the raw margins it is made of (clean, corrupted = donor
context, all-heads knock-in = the ceiling, and the global-set knock-in at bin k), per arm, as means over the kept events
of each note. The per-arm-gate read on the same aligned events is printed beside it for comparison.

  python scripts/rebuttal/plan3/a05d_both_gates.py --artifacts $A --prefix M6- \
      --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0 --kind P2C --k 40 --out $A/REBUTTAL/A0/a05d_tf_k40.json

Aggregates only (margins and counts); no note or trace text is read or printed. Decoding as read_knockin.py / m4_paired.py.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
try:
    from scipy.stats import binomtest, wilcoxon
    def sign_p(hi, lo):
        return float(binomtest(hi, hi + lo, 0.5).pvalue) if hi + lo else float("nan")
    def wilcoxon_two_sided(d):
        d = d[d != 0]
        return float(wilcoxon(d).pvalue) if len(d) >= 6 else float("nan")
except Exception:  # pragma: no cover
    def sign_p(hi, lo):
        return float("nan")
    def wilcoxon_two_sided(d):
        return float("nan")


def event_keys(nd: Path):
    """The note's events.jsonl as a list of (kind, code, mention_index, char_index); line i = event i. The key is NOT
    unique within a note (repeat mentions share it), so alignment across cells is by INDEX, after checking that the two
    cells' lists are identical (they are for arms of one student: the teacher's events, one tokenizer)."""
    return [(e["kind"], e["code"], e["mention_index"], e["char_index"])
            for e in (json.loads(l) for l in (nd / "events.jsonl").read_text().splitlines())]


def load_cell_note(nd: Path):
    """-> {event_index: {kind, clean, corr, all, ki: {k: {cfg: margin}}}} for the note's events that have a donor."""
    kinds = [json.loads(l)["kind"] for l in (nd / "events.jsonl").read_text().splitlines()]
    ev, byk = defaultdict(dict), defaultdict(dict)
    for l in (nd / "patch2.jsonl").read_text().splitlines():
        r = json.loads(l)
        if "k" in r:
            byk[r["event"]].setdefault(r["k"], {})[r["config"]] = r["margin"]
        else:
            ev[r["event"]][r["config"]] = r["margin"]
    out = {}
    for i, cfgs in ev.items():
        if not {"clean", "corr", "all"} <= set(cfgs):
            continue
        out[i] = {"kind": kinds[i], "clean": cfgs["clean"], "corr": cfgs["corr"], "all": cfgs["all"], "ki": byk.get(i, {})}
    return out


def pair_read(art: Path, prefix: str, a: str, b: str, kind: str, k: int, cfg: str, min_range: float, n_boot: int, seed: int):
    da, db = art / f"{prefix}{a}", art / f"{prefix}{b}"
    for d in (da, db):
        if not d.is_dir():
            raise SystemExit(f"missing cell {d}")
    done = lambda d: {p.name for p in d.iterdir() if (p / "pass2.done").exists()}
    notes = sorted(done(da) & done(db))
    per, tot = [], defaultdict(int)
    for n in notes:
        if event_keys(da / n) != event_keys(db / n):
            raise SystemExit(f"{n}: the two cells' events.jsonl differ (cross-tokenizer pair?) -- index alignment is not valid here")
        A, B = load_cell_note(da / n), load_cell_note(db / n)
        shared = [i for i in A if i in B and A[i]["kind"] == kind]
        tot["aligned"] += len(shared)
        both_a, both_b, own_a, own_b, raw = [], [], [], [], defaultdict(list)
        for key in shared:
            ra, rb = A[key], B[key]
            rng_a, rng_b = ra["all"] - ra["corr"], rb["all"] - rb["corr"]
            ka, kb = ra["ki"].get(k, {}), rb["ki"].get(k, {})
            if f"ki_{cfg}" not in ka or f"ki_{cfg}" not in kb:
                tot["no_bin"] += 1
                continue
            pa, pb = rng_a > min_range, rng_b > min_range
            tot["gate_A"] += pa; tot["gate_B"] += pb
            if pa:
                own_a.append((ka[f"ki_{cfg}"] - ra["corr"]) / rng_a)
            if pb:
                own_b.append((kb[f"ki_{cfg}"] - rb["corr"]) / rng_b)
            if not (pa and pb):
                continue
            tot["both"] += 1
            both_a.append((ka[f"ki_{cfg}"] - ra["corr"]) / rng_a)
            both_b.append((kb[f"ki_{cfg}"] - rb["corr"]) / rng_b)
            for nm, r, kk in (("A", ra, ka), ("B", rb, kb)):
                raw[f"{nm}_clean"].append(r["clean"]); raw[f"{nm}_corr"].append(r["corr"])
                raw[f"{nm}_all"].append(r["all"]); raw[f"{nm}_ki"].append(kk[f"ki_{cfg}"])
        row = {"note": n, "n_both": len(both_a), "n_own_A": len(own_a), "n_own_B": len(own_b)}
        if both_a:
            row.update({"A": float(np.mean(both_a)), "B": float(np.mean(both_b))})
            row.update({kk: float(np.mean(v)) for kk, v in raw.items()})
        if own_a and own_b:
            row.update({"A_own": float(np.mean(own_a)), "B_own": float(np.mean(own_b))})
        per.append(row)

    def summarize(rows, ka, kb):
        rows = [r for r in rows if ka in r and kb in r]
        d = np.array([r[ka] - r[kb] for r in rows])
        if not len(d):
            return {"notes": 0}
        rng = np.random.default_rng(seed)
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        hi, lo = int((d > 0).sum()), int((d < 0).sum())
        return {"notes": int(len(d)), "mean_A": float(np.mean([r[ka] for r in rows])), "mean_B": float(np.mean([r[kb] for r in rows])),
                "delta_mean": float(d.mean()), "delta_median": float(np.median(d)),
                "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5)),
                "higher": hi, "lower": lo, "sign_p": sign_p(hi, lo), "wilcoxon_p": wilcoxon_two_sided(d)}

    both = summarize(per, "A", "B")
    own = summarize(per, "A_own", "B_own")
    kept = [r for r in per if "A" in r]
    raw_means = {kk: float(np.mean([r[kk] for r in kept])) for kk in ("A_clean", "A_corr", "A_all", "A_ki", "B_clean", "B_corr", "B_all", "B_ki")} if kept else {}
    return {"pair": f"{a} - {b}", "prefix": prefix, "kind": kind, "k": k, "cfg": cfg, "min_range": min_range,
            "notes_shared": len(notes), "events": dict(tot), "both_gates": both, "own_gates_same_aligned_events": own,
            "raw_margins_mean_over_notes_of_per_note_means": raw_means, "per_note": per}


def fmt(s):
    if s.get("notes", 0) == 0:
        return "no notes"
    return (f"{s['delta_mean']:+.3f} [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}] (median {s['delta_median']:+.3f}; {s['higher']}/{s['lower']} of {s['notes']} notes; "
            f"sign p {s['sign_p']:.2g}, Wilcoxon p {s['wilcoxon_p']:.2g}); means {s['mean_A']:.3f} / {s['mean_B']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--prefix", default="M6-")
    ap.add_argument("--pairs", required=True, help="A:B,A2:B2 (cell names without the prefix); A − B")
    ap.add_argument("--kind", default="P2C")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--cfg", default="global")
    ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    art = Path(args.artifacts)
    res = []
    print(f"| pair ({args.prefix}, {args.kind}, k={args.k}) | notes | events aligned / gate A / gate B / both | Δ both gates (A − B) | Δ per-arm gates, same aligned events | raw margins A: clean / corr / all / ki@k | raw margins B |")
    print("|---|---|---|---|---|---|---|")
    for p in args.pairs.split(","):
        a, b = p.split(":")
        r = pair_read(art, args.prefix, a, b, args.kind, args.k, args.cfg, args.min_range, args.n_boot, args.seed)
        res.append(r)
        e, m = r["events"], r["raw_margins_mean_over_notes_of_per_note_means"]
        rawA = f"{m.get('A_clean', float('nan')):+.2f} / {m.get('A_corr', float('nan')):+.2f} / {m.get('A_all', float('nan')):+.2f} / {m.get('A_ki', float('nan')):+.2f}" if m else "—"
        rawB = f"{m.get('B_clean', float('nan')):+.2f} / {m.get('B_corr', float('nan')):+.2f} / {m.get('B_all', float('nan')):+.2f} / {m.get('B_ki', float('nan')):+.2f}" if m else "—"
        print(f"| {r['pair']} | {r['notes_shared']} | {e.get('aligned', 0)} / {e.get('gate_A', 0)} / {e.get('gate_B', 0)} / {e.get('both', 0)} | {fmt(r['both_gates'])} | {fmt(r['own_gates_same_aligned_events'])} | {rawA} | {rawB} |")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
