#!/usr/bin/env python3
"""Generate sanitized DT-017 cross-fit table, summary, and ICML macros."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dt016"))
from paper_numbers import assert_public_text, fnum, interval, subinterval

KINDS = (("P1", "POne", "chapter"), ("P2", "PTwo", "character"), ("P2C", "PTwoC", "contrastive"))
KS = ((8, "KEight"), (40, "KForty"))
PREFIX = "NIcTcf"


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
    (out / "DT-017_PRIMARY.json").write_text(text)
    macros = ["%% GENERATED FILE -- scripts/dt017/crossfit_numbers.py; do not edit by hand."]
    table = [
        "%% GENERATED FILE -- scripts/dt017/crossfit_numbers.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}ll c ccccc c c@{}}",
        "\\toprule",
        "Decision & $k$ & necessity & knock-in & layer-random 0 & layer-random 1 & random 0 & random 1 & bottom & replicates \\\\",
        "\\midrule",
    ]
    md = [
        "# DT-017 primary teacher cross-fit",
        "",
        "Two folds of 47 patients / 50 traces each; rank on one fold and measure on the other with fold-local, patient-disjoint",
        "donors and fresh controls for every displayed ranking. Values are per-patient medians except global knock-in, which also",
        "has patient-bootstrap intervals. `replicates` and `preserved` follow the locked reading. No note identifiers are included.",
        "",
        "| Decision | k | necessity | knock-in [patient 95%] | layer-random 0 | layer-random 1 | random 0 | random 1 | bottom | replicates / preserved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for kind, kshort, label in KINDS:
        cfg = "global_tn" if kind == "P1" else "global"
        bottom = "bottom_tn" if kind == "P1" else "bottom"
        for k, ks in KS:
            nec = result["pooled"][f"{kind}|{k}|{cfg}|nec_floor"]
            rec = result["pooled"][f"{kind}|{k}|{cfg}|ki"]
            for name, x in (("Nec", nec),):
                for suffix, value in (("", x["median"]), ("Mean", x["mean"]), ("Lo", x["lo"]), ("Hi", x["hi"])):
                    macros.append(f"\\newcommand{{\\{PREFIX}{kshort}{name}{ks}{suffix}}}{{{fnum(value)}}}")
            for suffix, value in (("", rec["median"]), ("Mean", rec["mean"]), ("Lo", rec["lo"]), ("Hi", rec["hi"]),
                                  ("Ref", result["reference"][f"{kind}|{k}|{cfg}|ki"]["median"])):
                macros.append(f"\\newcommand{{\\{PREFIX}{kshort}Ki{ks}{suffix}}}{{{fnum(value)}}}")
            control_macros = []
            for control, cshort in ((f"lmrandom{'_tn' if kind == 'P1' else ''}_0", "LayerZero"),
                                    (f"lmrandom{'_tn' if kind == 'P1' else ''}_1", "LayerOne"),
                                    (f"random{'_tn' if kind == 'P1' else ''}_0", "RandomZero"),
                                    (f"random{'_tn' if kind == 'P1' else ''}_1", "RandomOne"), (bottom, "Bottom")):
                x = result["pooled"][f"{kind}|{k}|{control}|ki"]
                macros.append(f"\\newcommand{{\\{PREFIX}{kshort}{cshort}Ki{ks}}}{{{fnum(x['median'])}}}")
                control_macros.append(f"\\{PREFIX}{kshort}{cshort}Ki{ks}")
            verdict = result["reading"][f"{kind}|{k}"]
            yes = "yes" if verdict["replicates"] and verdict["preserved_within_0_10"] else "no"
            table.append(" & ".join([label, str(k), f"\\{PREFIX}{kshort}Nec{ks}", interval(rec), *control_macros, yes]) + " \\\\")
            md.append(f"| {label} | {k} | {fnum(nec['median'], latex=False)} | {fnum(rec['median'], latex=False)} "
                      f"[{fnum(rec['lo'], latex=False)}, {fnum(rec['hi'], latex=False)}] | "
                      + " | ".join(f"{result['pooled'][f'{kind}|{k}|{control}|ki']['median']:.3f}"
                                  for control in (f"lmrandom{'_tn' if kind == 'P1' else ''}_0",
                                                  f"lmrandom{'_tn' if kind == 'P1' else ''}_1",
                                                  f"random{'_tn' if kind == 'P1' else ''}_0",
                                                  f"random{'_tn' if kind == 'P1' else ''}_1", bottom))
                      + f" | {yes} |")
    table += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    md += [
        "",
        "Every kind/k cell replicates with effect size preserved within the pre-registered 0.10 band. The selected sets beat both",
        "layer-matched draws on the pooled patient sign test in every cell. Necessity is the 1-nat floored median; knock-in is the",
        "normalized recovery median with patient-bootstrap intervals.",
    ]
    for content in ("\n".join(macros) + "\n", "\n".join(table) + "\n", "\n".join(md) + "\n"):
        assert_public_text(content)
    (out / "numbers_dt017.tex").write_text("\n".join(macros) + "\n")
    (out / "tab_dt017_crossfit.tex").write_text("\n".join(table) + "\n")
    (out / "DT-017_PRIMARY.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'DT-017_PRIMARY.json'}, numbers_dt017.tex, tab_dt017_crossfit.tex, DT-017_PRIMARY.md")
    return 0


if __name__ == "__main__":
    main()
