#!/usr/bin/env python3
"""Figure 4 (§4.5, "What carries the gain"): P2C mechanism recovery of every ablation arm on its own heads.

y = arm, x = M4 P2C knock-in recovery at k = 40 on the arm's own top-40 heads, MEDIAN over the 150 test notes (read_m4.py
via paper_numbers.py); one dot per seed. Reference lines per student: the untrained base (dotted), CoT-KD with fp32 master
weights (solid, band = seed range) and CoT-KD with bf16 weights (no fp32 master) like MISTILL (dashed; drawn once its own-heads cells
exist). The random-40 floors of the student's arms are given under the student's name. Panels:
  (a) positions x heads: MISTILL, RandHeads, RandPos, RandBoth (Qwen3-4B only)
  (b) the head side: MISTILL, RandHeads, k = 8, k = 100 (Qwen3-4B only), bottom-40
  (c) phases, terms, dose (Qwen3-4B): MISTILL, P1-only, P2-only, attention-only, interaction-only, lambda 0.03 / 0.03
Absolute values are not comparable across students (the floors differ), so each student has its own x-axis.

Reads only fig_data.json (written by scripts/paper_numbers.py on AICR); runs wherever matplotlib is:
  python scripts/fig_ablation.py --data <paper_numbers_out>/fig_data.json --out ~/research/drafts/stamp/figures/fig_ablation.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# palette: categorical slots 1-2 of the validated reference palette (CVD-safe as a pair), plus neutral inks
MISTILL_C, VANILLA_C = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

LABEL = {"mech": "MISTILL", "mech_randheads_t1": "RandHeads", "mech_randpos_t1": "RandPos", "mech_randboth_t1": "RandBoth",
         "mech_bottom_t1": "bottom-40", "mech_k8_t1": "k = 8", "mech_k100_t1": "k = 100",
         "mech_p1only_lam0_t1": "P1-only", "mech_p2only_lam0_t1": "P2-only", "mech_attnonly_t1": "attention-only",
         "mech_interonly_t1": "interaction-only", "mech_l0.03_0.03": "λ 0.03 / 0.03"}
PANELS = [
    ("(a) positions × heads", {"Qwen3-4B": ["mech", "mech_randheads_t1", "mech_randpos_t1", "mech_randboth_t1"],
                                     "SmolLM3-3B": ["mech", "mech_randheads_t1", "mech_randpos_t1"]}),
    ("(b) the head side", {"Qwen3-4B": ["mech", "mech_randheads_t1", "mech_k8_t1", "mech_k100_t1", "mech_bottom_t1"],
                           "SmolLM3-3B": ["mech", "mech_randheads_t1", "mech_k8_t1", "mech_bottom_t1"]}),
    ("(c) phases, terms, dose", {"Qwen3-4B": ["mech", "mech_p1only_lam0_t1", "mech_p2only_lam0_t1", "mech_attnonly_t1",
                                             "mech_interonly_t1", "mech_l0.03_0.03"]}),
]
STUDENTS = ("Qwen3-4B", "SmolLM3-3B")


def seeds_of(arms, arm):
    return [x for x in arms.get(arm, []) if x.get("p2c") is not None]


def xrange_for(st):
    """One x-range per student over every value the figure shows (arms, base, vanilla), padded."""
    vals = [x["p2c"] for arm in LABEL for x in seeds_of(st["arms"], arm)]
    vals += [x["p2c"] for ref in ("vanilla", "vanilla_bf16") for x in seeds_of(st["arms"], ref)]
    if st.get("base"):
        vals.append(st["base"]["p2c"])
    floors = [x["rand"] for arm in LABEL for x in seeds_of(st["arms"], arm) if x.get("rand") is not None]
    lo = min(vals) if vals else 0.0
    hi = max(vals) if vals else 1.0
    return max(0.0, lo - 0.03), min(1.02, hi + 0.03), (min(floors), max(floors)) if floors else None


def draw_refs(ax, st, y0, y1):
    arms = st["arms"]
    if st.get("base"):
        ax.plot([st["base"]["p2c"]] * 2, [y0, y1], color=MUTED, lw=1.0, ls=(0, (1, 1.5)), zorder=1)
    for ref, ls in (("vanilla", "-"), ("vanilla_bf16", (0, (4, 2)))):
        v = [x["p2c"] for x in seeds_of(arms, ref)]
        if not v:
            continue
        if len(v) > 1:
            ax.fill_betweenx([y0, y1], min(v), max(v), color=VANILLA_C, alpha=0.10, lw=0, zorder=0)
        ax.plot([sum(v) / len(v)] * 2, [y0, y1], color=VANILLA_C, lw=1.1, ls=ls, zorder=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", default="abc",
                    help="panel rows to draw by letter: abc (all), ab (the main text; legend below), c (the appendix)")
    args = ap.parse_args()
    panels = [p for p in PANELS if p[0][1] in args.panels]
    F = json.loads(Path(args.data).read_text())["ablation"]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0,
                         "xtick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    heights = [max(len(p[1].get(s, [])) for s in STUDENTS) for p in panels]
    fig, axes = plt.subplots(len(panels), 2, figsize=(5.5, 0.2 * sum(heights) + 1.1), squeeze=False,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.62, "wspace": 0.42})
    xr = {S: xrange_for(F[S]) for S in STUDENTS}
    for r, (title, spec) in enumerate(panels):
        for c, S in enumerate(STUDENTS):
            ax = axes[r][c]
            arms = spec.get(S)
            if not arms:
                ax.axis("off")
                continue
            st = F[S]
            n = len(arms)
            lo, hi, floor = xr[S]
            ax.set_xlim(lo, hi)
            ax.set_ylim(n - 0.4, -0.6)
            draw_refs(ax, st, -0.6, n - 0.4)
            for i, arm in enumerate(arms):
                seeds = seeds_of(st["arms"], arm)
                col = MISTILL_C if arm == "mech" else INK2
                if len(seeds) > 1:
                    ax.plot([min(x["p2c"] for x in seeds), max(x["p2c"] for x in seeds)], [i, i], color=col, lw=1.4,
                            solid_capstyle="round", zorder=2)
                for x in seeds:
                    ax.plot(x["p2c"], i, "o", ms=4.6, mfc=col, mec="white", mew=0.8, zorder=3)
                if not seeds:
                    ax.text(lo + 0.01, i, "pending", va="center", ha="left", fontsize=6.5, color=MUTED, style="italic")
            ax.set_yticks(range(n))
            ax.set_yticklabels([LABEL[a] + (f" (×{len(seeds_of(st['arms'], a))})" if len(seeds_of(st['arms'], a)) > 1 else "")
                                for a in arms], color=INK)
            ax.tick_params(axis="y", length=0, pad=3)
            ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#c3c2b7")
            if r == 0:
                sub = f"\nrandom-40 floor {floor[0]:.2f}\u2013{floor[1]:.2f}" if floor else ""
                ax.set_title(S + sub, fontsize=8, color=INK, pad=4, loc="center", linespacing=1.3)
            if c == 0:
                ax.text(-0.02, 1.02, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK,
                        fontweight="bold")
            if r == len(panels) - 1 or not panels[r + 1][1].get(S):
                ax.set_xlabel("P2C recovery (median over notes)", color=INK2, fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", ms=4.6, mfc=MISTILL_C, mec="white", label="MISTILL (one dot per seed)"),
               Line2D([], [], marker="o", ls="", ms=4.6, mfc=INK2, mec="white", label="ablation arm"),
               Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 1.5)), label="untrained base"),
               Line2D([], [], color=VANILLA_C, lw=1.1, label="CoT-KD, fp32 master (band: seeds)"),
               Line2D([], [], color=VANILLA_C, lw=1.1, ls=(0, (4, 2)), label="CoT-KD, bf16 weights (as MISTILL)")]
    if not panels[-1][1].get(STUDENTS[1]):        # legend in the empty cell of the last row
        axes[len(panels) - 1][1].legend(handles=handles, loc="center", frameon=False, fontsize=6.8, handlelength=2.2,
                                        borderaxespad=0)
    else:                                          # no empty cell: legend below the panels
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.8,
                   handlelength=2.2, columnspacing=1.2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
