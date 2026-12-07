#!/usr/bin/env python3
"""Appendix F figure (S2-B, R-C12): the residual swap at the locus against the code token, by layer.

Reads only fig_data.json["resid"] (written by scripts/paper_numbers_rebuttal.py from REBUTTAL/S2-B/teacher_readout.json;
read_resid_swap.py's per-layer medians, no per-mention values). Two panels over the layer grid {0, 4, ..., 36, 39}:
  left   the target chapter's margin drop (median over mentions, nats) when the residual after layer l is replaced by a
         different-chapter mention's: over the 8 tokens before the locus, read FORCED at the locus (dashed) and NATURAL
         at the code after the original continuation (solid); at the code token itself, natural (dotted).
  right  the donor chapter's margin rise, the same three series.
Vertical guides mark l* (the analysis layer, largest forced tail drop) and the code-token flip layer.

  python scripts/fig_resid.py --data ~/research/drafts/stamp/sections/generated/fig_data.json --out ~/research/drafts/stamp/figures/fig_resid.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TAIL_C, LOCUS_C, CODE_C = "#d55e00", "#0072b2", "#009e73"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = json.loads(Path(a.data).read_text())["resid"]
    grid = D["grid"]
    prof = {k: {p["layer"]: p for p in v} for k, v in D["profile"].items()}
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "axes.edgecolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0), sharex=True)
    for ax, key, title in ((axes[0], "target_drop_median", "target chapter: margin drop (nats)"), (axes[1], "donor_rise_median", "donor chapter: margin rise (nats)")):
        ax.plot(grid, [prof["tail_F"][l][key] for l in grid], "--", color=TAIL_C, lw=1.1, label="8-token tail swap, forced at the locus")
        ax.plot(grid, [prof["tail_N"][l][key] for l in grid], "-", color=TAIL_C, lw=1.3, marker="o", ms=2.4, label="8-token tail swap, natural at the code")
        ax.plot(grid, [prof["locus_N"][l][key] for l in grid], "-", color=LOCUS_C, lw=1.0, marker="s", ms=2.0, label="locus token only, natural at the code")
        ax.plot(grid, [prof["code_N"][l][key] for l in grid], ":", color=CODE_C, lw=1.3, marker="^", ms=2.4, label="code token, natural")
        ax.axvline(D["l_star"], color=MUTED, lw=0.6, ls="-.")
        ax.axvline(D["code_flip_layer"], color=MUTED, lw=0.6, ls="-.")
        ax.text(D["l_star"] + 0.4, ax.get_ylim()[1] * 0.97, r"$l^*$", color=MUTED, va="top", fontsize=6.5)
        ax.text(D["code_flip_layer"] + 0.4, ax.get_ylim()[1] * 0.97, "flip", color=MUTED, va="top", fontsize=6.5)
        ax.set_title(title, fontsize=7, loc="left")
        ax.set_xlabel("layer after which the residual is swapped")
        ax.set_xticks(grid)
        ax.grid(axis="y", color=GRID, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("nats (median over %d mentions)" % D["n_mentions"])
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout(w_pad=1.2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print(f"wrote {a.out}: l* {D['l_star']}, flip layer {D['code_flip_layer']}, ratio {D['transport_ratio_median']:.2f}, {D['n_mentions']} mentions")


if __name__ == "__main__":
    main()
