#!/usr/bin/env python3
"""Generate sanitized DT-016 B1 fixed-ranking results and ICML macros."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .paper_numbers import assert_public_text, fnum, interval, subinterval
else:
    from paper_numbers import assert_public_text, fnum, interval, subinterval

RANKS = (("base", "Base", "untrained-base ranking"), ("cot", "CoT", "CoT-KD ranking"),
         ("mistill", "Mistill", "MISTILL ranking"))
PREFIX = "NIcXval"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    result = json.loads(Path(args.input).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, allow_nan=False) + "\n"
    assert_public_text(text)
    (out / "DT-016_CROSS_B1.json").write_text(text)
    macros = [
        "%% GENERATED FILE -- scripts/dt016/cross_numbers.py; do not edit by hand.",
        "%% DT-016 B1: fixed rankings crossed with checkpoints on SmolLM3-3B bf16.",
    ]
    table = [
        "%% GENERATED FILE -- scripts/dt016/cross_numbers.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}l ccc ccc c@{}}",
        "\\toprule",
        "Ranking & normalized $\\Delta$ & unique-query & raw nats & ratio of sums & seed-level & seed $\\times$ note & seed means \\\\",
        "\\midrule",
    ]
    md = [
        "# DT-016 B1 — fixed-ranking by checkpoint crossing",
        "",
        "All contrasts are MISTILL − bf16 CoT-KD on SmolLM3-3B at P2C, k = 40, note-clustered over three seed pairs.",
        "Normalized values use common events and note-bootstrap intervals. Raw nats and ratio of sums are common-event",
        "point contrasts. Intervals are note bootstrap, seed-level t, and seed × shared-note. No note identifiers are included.",
        "",
        "| Ranking | normalized Δ [note 95%] | unique-query Δ | raw nats | ratio of sums | seed-level | seed × note | seed means |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for rank, short, label in RANKS:
        block = result["rankings"][rank]["metrics"]
        n = block["common"]["normalized"]
        u = block["unique_query"]["normalized"]
        raw = block["common"]["raw_ki_gain"]
        ros = block["common"]["ratio_of_sums"]
        base = f"{PREFIX}{short}"
        for suffix, value in (("Mean", n["mean"]), ("Lo", n["lo"]), ("Hi", n["hi"]),
                              ("SeedLo", (n.get("seed_level") or {}).get("lo")),
                              ("SeedHi", (n.get("seed_level") or {}).get("hi")),
                              ("TwoLo", (n.get("two_level") or {}).get("lo")),
                              ("TwoHi", (n.get("two_level") or {}).get("hi")),
                              ("UniqueMean", u["mean"]), ("UniqueLo", u["lo"]), ("UniqueHi", u["hi"]),
                              ("Raw", raw["mean"]), ("RawLo", raw["lo"]), ("RawHi", raw["hi"]),
                              ("Ros", ros["mean"]), ("RosLo", ros["lo"]), ("RosHi", ros["hi"])):
            macros.append(f"\\newcommand{{\\{base}{suffix}}}{{{fnum(value)}}}")
        for i, value in enumerate(result["reading"][rank]["per_pair_means"]):
            suffix = {0: "SZero", 1: "SOne", 2: "STwo"}[i]
            macros.append(f"\\newcommand{{\\{base}{suffix}Mean}}{{{fnum(value)}}}")
        seed_cells = " / ".join(fnum(x) for x in result["reading"][rank]["per_pair_means"])
        row = [
            label, interval(n), interval(u), f"\\{base}Raw", f"\\{base}Ros",
            subinterval(n.get("seed_level")), subinterval(n.get("two_level")), seed_cells,
        ]
        table.append(" & ".join(row) + " \\\\")
        md.append(f"| {label} | {fnum(n['mean'], latex=False)} [{fnum(n['lo'], latex=False)}, {fnum(n['hi'], latex=False)}] | "
                  f"{fnum(u['mean'], latex=False)} | {fnum(raw['mean'], latex=False)} | {fnum(ros['mean'], latex=False)} | "
                  f"{subinterval(n.get('seed_level'), latex=False)} | {subinterval(n.get('two_level'), latex=False)} | {seed_cells} |")
    for rank, short, _ in RANKS:
        for seed in range(3):
            others = [r for r, _, _ in RANKS if r != rank]
            for other in others:
                value = result["top40_overlaps"][str(seed)][rank][other]
                other_short = next(s for r, s, _ in RANKS if r == other)
                suffix = {0: "SZero", 1: "SOne", 2: "STwo"}[seed]
                macros.append(f"\\newcommand{{\\{PREFIX}{short}{other_short}Overlap{suffix}}}{{{value}}}")
    table += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    md += [
        "",
        f"Primary base-ranking result: positive = {str(result['reading']['base']['positive']).lower()}, "
        f"large = {str(result['reading']['base']['large']).lower()}, raw-supported = {str(result['reading']['base']['raw_supported']).lower()}.",
        f"All three fixed rankings are positive on every seed; only the MISTILL ranking exceeds the +0.10 bar. "
        f"Ranking-source range: {result['reading']['ranking_source_range']:.4f}.",
        "The large re-ranked gain is therefore partly ranking-dependent, with a smaller positive effect under every fixed ranking.",
    ]
    for content in ("\n".join(macros) + "\n", "\n".join(table) + "\n", "\n".join(md) + "\n"):
        assert_public_text(content)
    (out / "numbers_dt016_cross.tex").write_text("\n".join(macros) + "\n")
    (out / "tab_dt016_cross.tex").write_text("\n".join(table) + "\n")
    (out / "DT-016_CROSS_B1.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'DT-016_CROSS_B1.json'}, numbers_dt016_cross.tex, tab_dt016_cross.tex, DT-016_CROSS_B1.md")
    return 0


if __name__ == "__main__":
    main()
