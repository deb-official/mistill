#!/usr/bin/env python3
"""Figure 5 (§4.5): the learning curve -- task micro-F1 and M1 P2C at 0 / 100 / 250 / 500 training notes, CoT-KD vs MISTILL,
Qwen3-4B, 150 test notes, with each point's master-weight precision marked (filled = bf16 parameters, no fp32 master
copy; open = fp32 master weights).

Points: 0 = the untrained student; 100 and 250 = seed 0 (both arms bf16); 500 = every training note (config limit 0;
493 notes carry teacher targets), mean of three seeds with the seeds as small dots -- CoT-KD fp32 (DT-000), CoT-KD bf16
(DT-001 §7.6, drawn once its evaluations exist) and MISTILL bf16. The CoT-KD line changes precision between 250 and 500
notes; that segment is dashed, and the precision-matched bf16 point is joined by a solid segment.
Precision comes from each run's config.json (bf16_params), read by scripts/paper_numbers.py into fig_data.json.

  python scripts/fig_curve.py --data <paper_numbers_out>/fig_data.json --out ~/research/drafts/stamp/figures/fig_curve.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MISTILL_C, VANILLA_C = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SIZES = (0, 100, 250, 500)
PANELS = (("micro_f1", "task micro-F1"), ("m1_p2c", "M1 at P2C events, P(margin > 0)"))


def mean(v):
    return sum(v) / len(v) if v else None


def series(points, arm, met):
    """{n_train: (value or seed mean, [seed values], precision)} for one arm."""
    out = {}
    for n in SIZES:
        pts = [p for p in points if p["arm"] == arm and p["n_train"] == n and p.get(met) is not None]
        if pts:
            precs = {p["precision"] for p in pts}
            out[n] = (mean([p[met] for p in pts]), [p[met] for p in pts], precs.pop() if len(precs) == 1 else "mixed")
    return out


def marker(ax, x, y, col, prec, ms=5.2, z=4):
    filled = prec != "fp32"
    ax.plot(x, y, "o", ms=ms, mfc=col if filled else "white", mec=col, mew=1.2, zorder=z)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    C = json.loads(Path(args.data).read_text())["curve"]
    pts = C["points"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), gridspec_kw={"wspace": 0.32})
    for ax, (met, ylabel) in zip(axes, PANELS):
        base = series(pts, "base", met).get(0)
        van, bf, mis = series(pts, "vanilla", met), series(pts, "vanilla_bf16", met), series(pts, "mech", met)
        for s_, col in ((van, VANILLA_C), (mis, MISTILL_C)):         # the base point starts both lines
            if base:
                s_.setdefault(0, (base[0], base[1], None))
        # MISTILL: one precision throughout
        xs = [n for n in SIZES if n in mis]
        ax.plot(xs, [mis[n][0] for n in xs], color=MISTILL_C, lw=1.6, zorder=2, solid_capstyle="round")
        # CoT-KD: solid while bf16 (0-250), dashed into the fp32 point, solid into the bf16 point
        xs = [n for n in (0, 100, 250) if n in van]
        ax.plot(xs, [van[n][0] for n in xs], color=VANILLA_C, lw=1.6, zorder=2, solid_capstyle="round")
        if 250 in van and 500 in van:
            ax.plot([250, 500], [van[250][0], van[500][0]], color=VANILLA_C, lw=1.4, ls=(0, (3, 2)), zorder=2)
        if 250 in van and 500 in bf:
            ax.plot([250, 500], [van[250][0], bf[500][0]], color=VANILLA_C, lw=1.6, zorder=2)
        # markers (the base point in neutral ink), seeds at 500 as small dots
        for s_, col in ((van, VANILLA_C), (bf, VANILLA_C), (mis, MISTILL_C)):
            for n, (v, seeds, prec) in s_.items():
                if n == 0:
                    continue
                marker(ax, n, v, col, prec)
                if len(seeds) > 1:
                    for sv in seeds:
                        ax.plot(n + (8 if col == MISTILL_C else -8), sv, "o", ms=2.2, mfc=col if prec != "fp32" else "white",
                                mec=col, mew=0.6, alpha=0.85, zorder=3)
        if base:
            ax.plot(0, base[0], "o", ms=5.2, mfc=MUTED, mec="white", mew=0.8, zorder=4)
        if 500 not in bf:
            ax.annotate("bf16 CoT-KD\npending", xy=(500, ax.get_ylim()[0]), xytext=(-6, 4), textcoords="offset points",
                        ha="right", va="bottom", fontsize=6, color=MUTED, style="italic")
        ax.set_xticks(SIZES)
        ax.set_xticklabels(["0\n(base)", "100", "250", "500\n(all)"])
        ax.set_xlim(-30, 530)
        ax.set_xlabel("training notes", color=INK2, fontsize=7)
        ax.set_title(ylabel, fontsize=7.5, color=INK, loc="left", pad=4)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
    handles = [Line2D([], [], color=VANILLA_C, lw=1.6, marker="o", ms=5, mfc=VANILLA_C, mec=VANILLA_C, label="CoT-KD"),
               Line2D([], [], color=MISTILL_C, lw=1.6, marker="o", ms=5, mfc=MISTILL_C, mec=MISTILL_C, label="MISTILL"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec=INK2, label="bf16 parameters (no fp32 master)"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.2, label="fp32 master weights"),
               Line2D([], [], color=INK2, lw=1.4, ls=(0, (3, 2)), label="precision changes along the segment")]
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.36, top=0.9)     # exactly 5.5 in wide: include at \linewidth
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
