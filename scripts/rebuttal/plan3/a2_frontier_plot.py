#!/usr/bin/env python
"""DT-003 A2: the validation frontier per family over the λ grid (memo A2 §1.3 "the full validation frontier per family"), from the
selector's JSON (select_lambda.py --family): seed-0 validation micro-F1 and M1 P2C against λ for MISTILL (mech) and RandHeads pool 0,
boundary cells included, the picks marked. Writes <out>.png and <out>.pdf. CPU only.
  python scripts/rebuttal/plan3/a2_frontier_plot.py --mech $A/REBUTTAL/A2/select_mech.json \
      --rand $A/REBUTTAL/A2/select_mech_randheads_pool0.json --out $A/REBUTTAL/A2/frontier_val
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path, label):
    d = json.load(open(path))
    cells = {float(k): v for k, v in d["cells"].items()}
    lams = sorted(cells)
    return {"label": label, "lams": lams, "f1": [cells[l]["micro_f1"] for l in lams], "p2c": [cells[l]["p2c"] for l in lams],
            "valid": [cells[l]["valid"] for l in lams], "pick": float(d["pick"]), "n": d.get("n_val_notes"), "tie": d.get("tie")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mech", required=True); ap.add_argument("--rand", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fams = [load(a.mech, "MISTILL (teacher-ranked heads)"), load(a.rand, "RandHeads pool 0 (frozen random heads)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    styles = [dict(color="#1f5fbf", marker="o"), dict(color="#c0392b", marker="s")]
    for ax, key, ylab in ((axes[0], "f1", "validation micro-F1 (seed 0, 100 notes)"), (axes[1], "p2c", "validation M1 P2C")):
        for fam, st in zip(fams, styles):
            ax.plot(fam["lams"], fam[key], label=fam["label"], lw=1.6, ms=5, **st)
            i = fam["lams"].index(fam["pick"])
            ax.plot([fam["pick"]], [fam[key][i]], marker="*", ms=14, color=st["color"], mec="k", mew=0.6, ls="none")
        ax.set_xscale("log"); ax.set_xlabel("λ (attention + intermediate terms)"); ax.set_ylabel(ylab)
        ax.set_xticks(sorted({l for f in fams for l in f["lams"]})); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(alpha=0.25)
    axes[0].set_title("selection endpoint (★ = pick)", fontsize=9)
    axes[1].set_title("tie-break endpoint", fontsize=9)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Validation frontier per family (seed 0, 100 validation notes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=180); fig.savefig(a.out + ".pdf")
    for fam in fams:
        print(fam["label"], "λ:", fam["lams"], "F1:", [round(x, 4) for x in fam["f1"]], "P2C:", [round(x, 3) for x in fam["p2c"]], "pick", fam["pick"])
    print("wrote", a.out + ".png", a.out + ".pdf")


if __name__ == "__main__":
    main()
