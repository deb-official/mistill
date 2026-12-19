#!/usr/bin/env python3
"""ICML Figure 2: own-heads contrastive recovery (P2C, k = 40) across the MISTILL controls, two students side by side.

Reads the "ablation" key of fig_data.json (scripts/paper_numbers.py; the DT-008/009 control cells from
paper_numbers_dt009.py) and draws one dot per seed, a tick at the mean, the CoT-KD references as vertical lines and the
random-40-heads floor as a band. A row whose arm was never run on a student prints "not run" in that panel, and a cell
of a planned arm without data yet prints "pending"; a row with no data on either student is dropped unless --show-pending.

    python scripts/fig_icml_ablation.py --data <stamp>/sections/generated/fig_data.json --out <stamp>/figures/fig_icml_ablation.pdf

First draft by the Kimi Code CLI (2026-12-16); rows, real arm names, group layout and the not-run cells revised by hand.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# palette: categorical slots 1-2 of the reference palette (CVD-safe as a pair), plus neutral inks
MISTILL_C, VANILLA_C = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

STUDENTS = ("SmolLM3-3B", "Qwen3-4B")
TITLES = {"SmolLM3-3B": "SmolLM3-3B (other family)", "Qwen3-4B": "Qwen3-4B (same family)"}
SMOL = ("SmolLM3-3B",)
BOTH = STUDENTS

# DT-009 control targets come in two scopes: the attention target only (A) or both target terms (F).
FULL_SCOPE = {"mech_tuni_t1", "mech_trand0_t1", "mech_trand1_t1"}
MARKER_FULL = "s"

# DT-012 Part T arms (PLAN/DT-012-T.md; bf16, lambda 0.1, three seeds, both students): the run names as trained.
T_EVEN, T_CONST, T_SHUFFLE, T_ATTN, T_EQUAL, RANDHEADS_L = (
    "mech_tteven_bf16_l0.1", "mech_ttconst_bf16_l0.1", "mech_ttshuf_bf16_l0.1", "mech_ttattn_bf16_l0.1",
    "mech_ttequal_bf16_l0.1", "mech_randl_lm0_bf16_l0.1")


@dataclass(frozen=True)
class RowSpec:
    group: str
    label: str
    arms: tuple[str, ...] = ()
    students: tuple[str, ...] = BOTH     # where the arm is run or planned; elsewhere the cell prints "not run"
    base: bool = False


def rows_for(student: str | None = None, smol_fp32_arm: str = "mech_fp32_l0.001") -> list[RowSpec]:
    """The row list (same labels for both students; the fp32 MISTILL row reads the λ the selection picks on SmolLM3-3B)."""
    if student is not None and student not in STUDENTS:
        raise ValueError(f"unknown student: {student}")
    fp32 = smol_fp32_arm if student == "SmolLM3-3B" else "mech_fp32_l0.01"
    return [
        RowSpec("references", "untrained", base=True),
        RowSpec("references", "CoT-KD (fp32)", ("vanilla",)),
        RowSpec("references", "CoT-KD (bf16)", ("vanilla_bf16",)),
        RowSpec("references", "Feature-KD", ("feature_kd",)),
        RowSpec("MISTILL", "MISTILL (bf16)", ("mech",)),
        RowSpec("MISTILL", "MISTILL (fp32)", (fp32,)),
        RowSpec("where", "random positions", ("mech_randpos_t1",)),
        RowSpec("where", "random positions and heads", ("mech_randboth_t1",)),
        RowSpec("which teacher heads", "all heads of the ranked layers", ("mech_tuniA_t1", "mech_tuni_t1"), SMOL),
        RowSpec("which teacher heads", "40 random teacher heads",
                ("mech_trand0A_t1", "mech_trand1A_t1", "mech_trand0_t1", "mech_trand1_t1"), SMOL),
        RowSpec("what the target needs", "even attention (T-even)", (T_EVEN,)),
        RowSpec("what the target needs", "... and constant signal (T-const)", (T_CONST,)),
        RowSpec("what the target needs", "shuffled targets (T-shuffle)", (T_SHUFFLE,)),
        RowSpec("what the target needs", "heads chosen by attention (T-attn)", (T_ATTN,)),
        RowSpec("what the target needs", "equal head weights (T-equal)", (T_EQUAL,)),
        RowSpec("which supervised heads", "40 random heads",
                ("mech_randheads_t1", "mech_randheads_pool0_t1")),
        RowSpec("which supervised heads", "… from the ranked layers", (RANDHEADS_L,)),
        RowSpec("which supervised heads", "bottom-40 (most negative)", ("mech_bottom_t1",)),
        RowSpec("which supervised heads", "all pool-layer heads, unranked", ("mech_uniform_t1",), ("Qwen3-4B",)),
        RowSpec("terms", "interaction term only", ("mech_interonly_t1",)),
    ]


def seeds_of(arms, arm):
    return [x for x in arms.get(arm, []) if x.get("p2c") is not None]


def entries(st, row):
    if row.base:
        b = st.get("base")
        return [("base", b)] if b and b.get("p2c") is not None else []
    return [(arm, s) for arm in row.arms for s in seeds_of(st["arms"], arm)]


def visible(data, smol_fp32_arm, show_pending):
    """Row indices kept: every row with --show-pending, else rows with data on at least one student."""
    per = {s: rows_for(s, smol_fp32_arm) for s in STUDENTS}
    n = len(per[STUDENTS[0]])
    keep = [i for i in range(n) if show_pending or any(entries(data[s], per[s][i]) for s in STUDENTS)]
    return {s: [per[s][i] for i in keep] for s in STUDENTS}


def layout(rows):
    """y of each row and of each group header: a header takes its own 0.95-high line above its group."""
    ys, heads, y, prev = [], [], 0.0, None
    for r in rows:
        if r.group != prev:
            heads.append((y, r.group))
            y += 0.95
            prev = r.group
        ys.append(y)
        y += 1.0
    return ys, heads, y


def xrange_for(st, rows):
    vals, floors = [], []
    for r in rows:
        for _, s in entries(st, r):
            vals.append(s["p2c"])
            if s.get("rand") is not None:
                floors.append(s["rand"])
    floor = max(floors) if floors else None
    if not vals:
        return 0.0, 1.0, floor
    lo = max(0.0, math.floor((min(vals) - 0.04) * 10) / 10)    # each panel starts near its lowest arm (not at 0)
    return lo, min(1.02, max(vals) + 0.03), floor


def draw_refs(ax, st, y0, y1):
    b = st.get("base")
    if b and b.get("p2c") is not None:
        ax.plot([b["p2c"]] * 2, [y0, y1], color=MUTED, lw=1.0, ls=(0, (1, 1.5)), zorder=1)
    for ref, ls in (("vanilla", "-"), ("vanilla_bf16", (0, (4, 2)))):
        v = [x["p2c"] for x in seeds_of(st["arms"], ref)]
        if not v:
            continue
        if len(v) > 1:
            ax.fill_betweenx([y0, y1], min(v), max(v), color=VANILLA_C, alpha=0.10, lw=0, zorder=0)
        ax.plot([sum(v) / len(v)] * 2, [y0, y1], color=VANILLA_C, lw=1.1, ls=ls, zorder=1)


def make_figure(data, smol_fp32_arm="mech_fp32_l0.001", show_pending=False):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0,
                         "xtick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows_by = visible(data, smol_fp32_arm, show_pending)
    labels = rows_by[STUDENTS[0]]
    ys, heads, ymax = layout(labels)
    height = 0.155 * ymax + 0.81
    fig, axes = plt.subplots(1, 2, figsize=(6.75, height), squeeze=False)
    fig.subplots_adjust(left=0.265, right=0.992, bottom=0.56 / height, top=1 - 0.27 / height, wspace=0.12)
    any_full = any_band = False

    for col, student in enumerate(STUDENTS):
        ax, st, srows = axes[0][col], data[student], rows_by[student]
        lo, hi, floor = xrange_for(st, srows)
        y0, y1 = -0.3, ymax - 0.2
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.set_ylim(y1, y0)
        if floor is not None and floor > lo:
            ax.axvspan(lo, floor, color=GRID, alpha=0.42, lw=0, zorder=-1)
        any_band |= floor is not None and floor > lo
        draw_refs(ax, st, y0, y1)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for yh, g in heads:
            ax.axhline(yh - 0.1, color=GRID, lw=0.55, zorder=2)
            if col == 0:
                ax.text(-0.012, yh + 0.3, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=6.4, color=MUTED, style="italic")
        for y, row in zip(ys, srows):
            got = entries(st, row)
            if not got:
                if student not in row.students:
                    ax.text(lo + 0.008 * (hi - lo), y, "not run", ha="left", va="center", fontsize=6.0,
                            color=MUTED, zorder=5)
                else:                     # planned here; the row is shown because the other student has data
                    ax.text(lo + 0.008 * (hi - lo), y, "pending", ha="left", va="center", fontsize=6.0,
                            color=MUTED, style="italic", zorder=5)
                continue
            color = MISTILL_C if row.group == "MISTILL" else INK2
            vals = [s["p2c"] for _, s in got]
            mean = sum(vals) / len(vals)
            ax.plot([mean, mean], [y - 0.3, y + 0.3], color=color, lw=1.15, solid_capstyle="butt", zorder=4)
            hollow = len(got) == 1
            for arm, s in got:
                full = arm in FULL_SCOPE
                any_full |= full
                ax.plot(s["p2c"], y, marker=MARKER_FULL if full else "o", ls="", ms=3.4,
                        mfc="none" if hollow else color, mec=color if hollow else "white",
                        mew=0.9 if hollow else 0.5, zorder=3, gid="ablation-seed")
        ax.set_yticks(ys)
        if col == 0:
            ax.set_yticklabels([r.label for r in labels], color=INK)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(axis="y", length=0, pad=3)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        title = TITLES[student] + (f"; random-40 floor {floor:.2f}" if floor is not None and floor <= lo else "")
        ax.set_title(title, fontsize=8, color=INK, pad=3)
        ax.set_xlabel("own-heads recovery, contrastive decision (k = 40)", color=INK2, fontsize=6.7, labelpad=2)

    handles = [
        Line2D([], [], marker="o", ls="", ms=3.4, mfc=INK2, mec="white", label="seed (tick = mean)"),
        Line2D([], [], marker="o", ls="", ms=3.4, mfc="none", mec=INK2, label="one seed"),
    ]
    if any_full:
        handles.append(Line2D([], [], marker=MARKER_FULL, ls="", ms=3.4, mfc=INK2, mec="white",
                              label="both target terms replaced"))
    handles += [
        Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 1.5)), label="untrained"),
        Line2D([], [], color=VANILLA_C, lw=1.1, label="CoT-KD fp32"),
        Line2D([], [], color=VANILLA_C, lw=1.1, ls=(0, (4, 2)), label="CoT-KD bf16"),
    ]
    if any_band:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, lw=0, label="random 40 heads"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=len(handles),
               frameon=False, fontsize=6.1, handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--show-pending", action="store_true")
    ap.add_argument("--smol-fp32-arm", default="mech_fp32_l0.001",
                    help="SmolLM3-3B's fp32 MISTILL arm (the lambda select_lambda.py picks; DT-012 Part P)")
    args = ap.parse_args(argv)
    data = json.loads(Path(args.data).read_text())["ablation"]
    fig = make_figure(data, smol_fp32_arm=args.smol_fp32_arm, show_pending=args.show_pending)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"wrote {out} and {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
