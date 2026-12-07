#!/usr/bin/env python3
"""DT-004 Stage 3 (PLAN §5.4, lock-brief L6): the base student's decoding-repeat spread on `mq_val` -- the eval-noise floor of ONE
checkpoint, from which the lock fixes the selector's tie band and the validity floor. Reads R repeat directories of
`eval_student.py --task musique` (each `metrics.json` with per-instance answer F1 / EM in manifest order, `predictions.jsonl` with
validity) and reports, at each prefix size n of the frozen `mq_val` order: per-repeat answer F1, EM and valid rate; across repeats the
mean, SD, range and the largest pairwise |ΔF1|; the paired per-question SD of repeat differences. It proposes no band: the rule that
turns these numbers into a band is a lock decision (memo B2 §7, L6). Numbers only; no generation text is read.

  python scripts/dt004/tieband_read.py --data $D/data/musique/mq_val --runs $A/DT-004/eval/tieband/base_r{0,1,2,3,4} --prefixes 300,600,1203 --md .../TIEBAND.md
"""
import argparse, itertools, json, statistics as st
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="train"); ap.add_argument("--prefixes", default="300,600,1203"); ap.add_argument("--md", default="")
    a = ap.parse_args()
    man = [json.loads(l) for l in (Path(a.data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    ids = [m["example_id"] for m in man if m.get("split", a.split) == a.split]
    reps = []
    for r in a.runs:
        met = json.loads((Path(r) / "metrics.json").read_text())
        f1, em = met["per_instance"]["answer_f1"], met["per_instance"]["answer_em"]
        assert len(f1) == len(ids), f"{r}: {len(f1)} per-instance rows vs {len(ids)} manifest rows"
        val = {}
        for l in (Path(r) / "predictions.jsonl").read_text().splitlines():
            if l.strip():
                x = json.loads(l); val[x["example_id"]] = bool(x.get("answer_valid"))
        reps.append({"name": Path(r).name, "f1": f1, "em": em, "valid": [val.get(i, False) for i in ids]})
    md = [f"# Base Qwen3-4B decoding repeats on `mq_val` ({len(reps)} repeats; {len(ids)} questions in the frozen order)", ""]
    for n in [int(x) for x in a.prefixes.split(",") if x]:
        n = min(n, len(ids))
        F = [st.mean(r["f1"][:n]) for r in reps]; E = [st.mean(r["em"][:n]) for r in reps]; V = [st.mean(r["valid"][:n]) for r in reps]
        pair = [abs(x - y) for x, y in itertools.combinations(F, 2)]
        dsd = [st.pstdev([reps[i]["f1"][q] - reps[j]["f1"][q] for q in range(n)]) for i, j in itertools.combinations(range(len(reps)), 2)]
        md += [f"## prefix n = {n}", "", "| repeat | answer F1 | EM | valid rate |", "|---|---|---|---|"]
        md += [f"| {r['name']} | {f:.4f} | {e:.4f} | {v:.4f} |" for r, f, e, v in zip(reps, F, E, V)]
        md += ["", f"- F1 across repeats: mean {st.mean(F):.4f}, SD {st.stdev(F) if len(F) > 1 else float('nan'):.4f}, range {max(F) - min(F):.4f}, "
                   f"largest pairwise |ΔF1| {max(pair) if pair else float('nan'):.4f}",
               f"- per-question SD of repeat-pair F1 differences (median over pairs): {st.median(dsd) if dsd else float('nan'):.4f} "
               f"→ implied SD of a mean difference at this n ≈ {st.median(dsd) / n ** 0.5 if dsd else float('nan'):.4f}",
               f"- valid rate across repeats: min {min(V):.4f}, mean {st.mean(V):.4f}", ""]
    text = "\n".join(md); print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
