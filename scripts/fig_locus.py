#!/usr/bin/env python3
"""Figure 3 of the ICLR paper (R-C6): where the chapter is decided, and by which heads.

Reads the HD-001 prose-locus readouts (aggregate statistics only -- head names and numbers; no
note or trace text, no token strings) and draws three panels:

  a  The locus (WALKTHROUGH/CHARACTERIZATION.md §5). Top: the distance d from the locus to the
     chapter letter for the mentions decided in the reasoning window (locus.json
     categories.all: the reader's d bins 1-8 / 9-16 / 17-64 / 65-512, median, p10-p90; 750 of
     2,064 mentions). Bottom: the class of the locus token for those mentions (d >= 1): share of
     loci per class (bar) against the class's base rate over window tokens (tick), and the lift
     = share at the locus / base rate, exactly as read_locus.py prints it (locus.json
     locus_token: locus_window / base).
  b  Locus necessity of the global prose-time set (§7.5, pass B; locus_sets.json necessity.all):
     share of the forced chapter margin destroyed by mean-ablating the prose-time top-k
     (k in read_locus_sets.BINS) at the window (prose) positions only and at the suffix positions
     only, against count-matched random heads and the bottom-k of the prose-time ranking (window
     positions); the emission set's top-16 restricted the same two ways comes from pass A
     (locus.json faithfulness.all: emis_top16_win / emis_top16_suf). Points are medians over
     the 100 notes of per-note means over the 804 attributed mentions; whiskers are the p10-p90
     of those per-note means (the readers store these two percentiles, not the per-note values,
     so this is the spread across notes, not a confidence interval; no bootstrap is possible
     from the local artifacts).
  c  What the heads read at the locus token in the natural context (§7.5; locus_sets.json
     read.locus): share of attention on the note, on the region (the emitted chapter's inventory
     lines: read_locus_sets.REGION) and on the reasoning prose, mean over the 804 loci, for the
     prose-time top-16, the emission top-16, the prose-time bottom-16 and 16 random heads; the
     region bars carry the region lift (median over loci). No per-note values -> no error bars.

Nothing is re-estimated: every value is read from the readers' JSON (read_locus.py wrote
locus.json; read_locus_sets.py wrote locus_sets.json; locus_sets.py wrote read_locus_panel.json;
read_locus.py wrote head_sets_locus.json). The only arithmetic is the lift ratio of panel a.

Output: a vector PDF for the ICLR text width (5.5 x 2.2 in), Okabe-Ito colours shared with
fig_readside.py (prose-time set vermillion, emission set blue, bottom reddish purple, random
grey), 7-pt text, no title. Every plotted number is printed; a check table compares each with the
walkthrough (§5, §7.5) or, where it is silent, the readout logs (LOCUS.log, LOCUS_SETS.log), and
also checks the caption numbers. The run exits 1 on any unexplained mismatch or if any text
falls outside the canvas.

usage: python scripts/fig_locus.py [--artifacts DIR] [--out PDF] [--png PNG]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib import font_manager                              # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402

from read_locus_sets import BINS, REGION                         # noqa: E402  (the reader's set sizes and region)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = REPO / "artifacts" / "HD-001"
DEFAULT_OUT = REPO.parents[1] / "drafts" / "stamp" / "figures" / "fig_locus.pdf"   # the paper checkout

# ---------------------------------------------------------------- colours (shared with fig_readside.py)
PROSE_T = "#D55E00"           # Okabe-Ito vermillion: the prose-time set (P1 ranking over the window)
EMISSION = "#0072B2"          # Okabe-Ito blue: the emission set (P1 ranking at the code token)
BOTTOM = "#CC79A7"            # Okabe-Ito reddish purple: bottom-k of the prose-time ranking
RANDOM = "#BBBBBB"            # neutral grey: random heads
NEUTRAL = "#5F5F5F"           # panel a (mentions and tokens, not head sets)
INK, MUTED, GRID = "#222222", "#555555", "#E6E6E6"
GROUPS = (("prose_top", "prose-time set", PROSE_T, "o"), ("emission_top", "emission set", EMISSION, "D"),
          ("prose_bottom", "prose-time bottom", BOTTOM, "v"), ("random", "random", RANDOM, "s"))

W, H = 5.5, 2.2
Y0, PH = 0.42, 1.36           # plot band of all panels (inches from the bottom, height)
LETTER_Y = 2.02               # top of the panel letters, just under the legend band

# locus-token classes (read_locus.py `classes`), in display order: the three description-word
# classes (own code, same chapter, other chapter), then the rest
CLASS_ROWS = (("desc_self", "own code"), ("desc_chapter", "same chapter"), ("desc_other", "other chapter"),
              ("prose", "other prose"), ("punct", "punctuation"), ("code", "code string"))

# walkthrough numbers, verbatim (§5.2, §5.3, §7.5); the logs where the walkthrough is silent
WALK_CLASSES = {"desc_self": ("2.3%", "32.0%", "13.8"), "desc_chapter": ("5.4%", "22.4%", "4.2"),
                "desc_other": ("15.8%", "4.8%", "0.3"), "prose": ("48.0%", "34.7%", "0.7"),
                "punct": ("13.9%", "3.7%", "0.3"), "code": ("14.5%", "2.4%", "0.2")}   # base, at locus d>=1, lift
LOG_LIFT = {"desc_self": "13.84", "desc_chapter": "4.17", "desc_other": "0.30", "prose": "0.72",
            "punct": "0.27", "code": "0.16"}                                        # LOCUS.log, 'lift d>0'
WALK_NEC = {  # §7.5 pass-B table (median, p10-p90) and pass-A position table
    "prose_top8_win": ("1.00", "0.58–1.38"), "prose_top16_win": ("1.32", "0.88–1.76"),
    "prose_top40_win": ("1.69", "1.18–2.14"), "prose_top8_suf": ("0.45", None), "prose_top16_suf": ("0.48", None),
    "prose_top40_suf": ("0.77", None), "rand8_win": ("0.02", None), "rand16_win": ("0.01", None),
    "rand40_win": ("0.07", None), "bot8_win": ("−0.11", None), "bot16_win": ("−0.01", None),
    "bot40_win": ("0.09", None), "emis_top16_win": ("0.16", None), "emis_top16_suf": ("1.01", None)}
LOG_SPREAD = {  # LOCUS_SETS.log p10..p90 where §7.5 gives none (pass A prints no spread for the emission set)
    "prose_top8_suf": "0.27–0.63", "prose_top16_suf": "0.28–0.66", "prose_top40_suf": "0.49–1.06",
    "rand8_win": "−0.02–0.06", "rand16_win": "−0.03–0.08", "rand40_win": "−0.03–0.21",
    "bot8_win": "−0.31–0.08", "bot16_win": "−0.26–0.22", "bot40_win": "−0.26–0.54"}
WALK_READ = {  # §7.5 'what the prose-time heads read' table: region, note, prose, lift
    "prose_top": ("0.080", "0.253", "0.417", "4.5"), "emission_top": ("0.060", "0.199", "0.363", "3.1"),
    "prose_bottom": ("0.054", "0.171", "0.560", "2.9"), "random": ("0.047", "0.080", "0.270", "1.9")}
KNOWN: dict[str, str] = {}    # no explained discrepancies


def style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fam, "DejaVu Sans"], "font.size": 7,
        "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.edgecolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    return fam


def axes_in(fig, x0, y0, w, h):
    return fig.add_axes((x0 / W, y0 / H, w / W, h / H))


def canvas_overflow(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        e = t.get_window_extent(r)
        if e.x0 < -0.5 or e.y0 < -0.5 or e.x1 > fig.bbox.width + 0.5 or e.y1 > fig.bbox.height + 0.5:
            bad.append(t.get_text().replace("\n", " / "))
    return bad


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, panel, element, value, fmt, ref, source):
        shown = value if isinstance(value, str) else format(value, fmt)
        self.rows.append((panel, element, value, shown, ref, source))

    @staticmethod
    def _norm(s):
        return "".join(s.replace("−", "-").replace("–", "..").replace("+", "").replace(",", "").split())

    def report(self, known):
        print("\n== check table: every plotted (and caption) value vs the walkthrough (or the readout log where it is silent) ==")
        print(f"{'panel':7s} {'element':44s} {'value':>9s} {'shown':>11s} {'reference':>11s}  {'source':24s} match")
        n = ok = expl = 0
        notes = []
        for panel, el, v, shown, ref, src in self.rows:
            vs = v if isinstance(v, str) else f"{v:.4f}"
            if ref is None:
                m = "n/a"
            else:
                n += 1
                if self._norm(shown) == self._norm(ref):
                    m = "yes"; ok += 1
                elif el in known:
                    m = f"no [{len(notes) + 1}]"; expl += 1
                    notes.append(f"[{len(notes) + 1}] {el}: {known[el]}")
                else:
                    m = "NO"
            print(f"{panel:7s} {el:44s} {vs:>9s} {shown:>11s} {ref or '-':>11s}  {src:24s} {m}")
        bad = n - ok - expl
        print(f"{ok}/{n} match; {expl} explained discrepancies; {bad} unexplained mismatches")
        for s in notes:
            print(s)
        return bad


def pct(x, dp=0):
    return f"{100 * x:.{dp}f}%"


# ------------------------------------------------------------------------------------------ panel a
def panel_a(fig, L, ck):
    cat = L["categories"]["all"]
    n, nwin = cat["n"], round(cat["window"] * cat["n"])
    bins = cat["d_bins"]
    assert sum(bins.values()) == nwin, (bins, nwin)
    lt = L["locus_token"]
    cls = lt["classes"]
    base = {c: lt["base"][i] for i, c in enumerate(cls)}
    locw = {c: lt["locus_window"][i] for i, c in enumerate(cls)}
    lift = {c: locw[c] / base[c] for c in cls}                     # read_locus.py: loc_w[i] / base[i]

    # a1: the distance d, in the reader's bins (tokens before the letter), and the counts behind it
    keys = list(bins)
    ax = axes_in(fig, 0.40, 1.06, 0.50, Y0 + PH - 1.06)
    XMAX_D = 480
    ax.barh(range(len(keys)), [bins[k] for k in keys], height=0.6, color=NEUTRAL, lw=0)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(0, XMAX_D)
    ax.set_yticks(range(len(keys)), [k.replace("-", "–") for k in keys])
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for i, k in enumerate(keys):
        if bins[k] > 0.6 * XMAX_D:
            ax.text(bins[k] - 10, i, f"{bins[k]}", ha="right", va="center", color="white")
        else:
            ax.text(bins[k] + 10, i, f"{bins[k]}", ha="left", va="center")
    ax.text(0.14 / W, (Y0 + PH + 0.03) / H, "d = tokens before the letter", transform=fig.transFigure, ha="left",
            va="bottom")
    fig.text(0.06 / W, (Y0 + 0.02) / H,
             f"{nwin} of {n:,} mentions\n({pct(cat['window'])}) decided in\nthe window;\nmedian d = {cat['d_median']:.0f}",
             ha="left", va="bottom", color=MUTED, linespacing=1.15)

    # a2: the class of the locus token (d >= 1): share of loci (bar) vs base rate over window tokens (tick)
    bx = axes_in(fig, 1.66, Y0, 0.46, PH)
    rows, y = [], 1.0                                                   # row 0 holds the group header
    for i, (c, name) in enumerate(CLASS_ROWS):
        if i == 3:
            y += 0.4
        rows.append((c, name, y))
        y += 1
    bx.set_ylim(y - 0.5, -0.5)
    XMAX_C = 0.5
    bx.set_xlim(0, XMAX_C)
    for c, name, yy in rows:
        bx.barh(yy, locw[c], height=0.6, color=NEUTRAL, lw=0)
        bx.plot([base[c]] * 2, [yy - 0.42, yy + 0.42], color=INK, lw=1.0, solid_capstyle="butt")
    bx.set_yticks([yy for _, _, yy in rows], [name for _, name, _ in rows])
    bx.tick_params(axis="y", length=0, colors=INK)
    bx.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    bx.xaxis.grid(True, color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    bx.text(1.04 / W, 0, "description word of", ha="left", va="center",
            transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, bx.transData),
            style="italic", color=MUTED)
    lt_tr = matplotlib.transforms.blended_transform_factory(fig.transFigure, bx.transData)
    bx.text(2.31 / W, 0, "lift", ha="right", va="center", transform=lt_tr)
    for c, name, yy in rows:
        bx.text(2.31 / W, yy, f"{lift[c]:.1f}", ha="right", va="center", transform=lt_tr)
    fig.text(1.89 / W, 0.03 / H, "share of loci (bars),\nof window tokens (ticks)", ha="center", va="bottom",
             linespacing=1.05)
    fig.text(0.02 / W, LETTER_Y / H, "a", fontsize=8.5, fontweight="bold", ha="left", va="top")

    print(f"== panel a: {n} chapter mentions; decided in the window {nwin} ({pct(cat['window'], 1)}) ==")
    print("   d bins: " + ", ".join(f"{k}: {v}" for k, v in bins.items()) +
          f"; median {cat['d_median']}; p10-p90 {cat['d_p10_p90']}")
    print(f"   outcomes: at the code token {pct(cat['at_q'], 1)}, window {pct(cat['window'], 1)}, inherited "
          f"{pct(cat['inherited'], 1)}, probe failure {pct(cat['probe_fail'], 1)}, censored {pct(cat['censored'], 2)}")
    print(f"   transition: median jump {L['transition']['jump_median']:+.3f} nats")
    print(f"   {'class':14s} {'base':>7s} {'locus d>=1':>11s} {'lift':>6s}")
    for c, name, _ in rows:
        print(f"   {c:14s} {base[c]:7.4f} {locw[c]:11.4f} {lift[c]:6.2f}")
    ck.add("a", "mentions (all)", f"{n:,}", "", "2,064", "§5.2")
    ck.add("a", "decided in the window, n", f"{nwin}", "", "750", "§5.2")
    ck.add("a", "decided in the window, share", cat["window"] * 100, ".0f", "36", "§5.2 (36%)")
    for k, ref in zip(keys, ("413", "118", "151", "68")):
        ck.add("a", f"d bin {k}", f"{bins[k]}", "", ref, "§5.2")
    ck.add("a", "median d (label)", cat["d_median"], ".0f", "7", "§5.2")
    ck.add("a", "d p10-p90 (caption)", f"{cat['d_p10_p90'][0]:.0f}–{cat['d_p10_p90'][1]:.0f}", "", "1–55", "§5.2")
    for c, name, _ in rows:
        wb, wl, wlift = WALK_CLASSES[c]
        ck.add("a", f"class {name}: base rate (tick)", base[c] * 100, ".1f", wb.rstrip("%"), "§5.3")
        ck.add("a", f"class {name}: share of loci d>=1 (bar)", locw[c] * 100, ".1f", wl.rstrip("%"), "§5.3")
        ck.add("a", f"class {name}: lift (shown)", lift[c], ".1f", wlift, "§5.3")
        ck.add("a", f"class {name}: lift (2 dp)", lift[c], ".2f", LOG_LIFT[c], "LOCUS.log")
    ck.add("caption", "at the code token", cat["at_q"] * 100, ".0f", "2", "§5.2 (2%)")
    ck.add("caption", "inherited", cat["inherited"] * 100, ".0f", "29", "§5.2 (29%)")
    ck.add("caption", "probe failure", cat["probe_fail"] * 100, ".0f", "32", "§5.2 (32%)")
    ck.add("caption", "censored", cat["censored"] * 100, ".1f", "0.3", "§5.2 (0.3%)")
    ck.add("caption", "transition step (nats)", L["transition"]["jump_median"], "+.2f", "+8.25", "§5.2")
    ck.add("caption", "first code of a note, median d", L["categories"]["first_of_note"]["d_median"], ".0f", "23",
           "§5.2")


# ------------------------------------------------------------------------------------------ panel b
def panel_b(fig, L, S, ck):
    nec = S["necessity"]["all"]
    pa = L["faithfulness"]["all"]
    ks = list(BINS)
    xs = {k: i for i, k in enumerate(ks)}
    YL = (-0.4, 2.25)
    X0, WL, G, WR = 2.78, 0.80, 0.06, 0.42
    axl = axes_in(fig, X0, Y0, WL, PH)
    axr = axes_in(fig, X0 + WL + G, Y0, WR, PH)
    DX = {"prose": -0.27, "emis": -0.09, "rand": 0.09, "bot": 0.27}
    series_l = (("prose_top{k}_win", PROSE_T, "o", DX["prose"]), ("rand{k}_win", RANDOM, "s", DX["rand"]),
                ("bot{k}_win", BOTTOM, "v", DX["bot"]))
    series_r = (("prose_top{k}_suf", PROSE_T, "o", -0.14),)
    plotted = []

    def point(ax, x, e, c, m):
        ax.plot([x, x], [e["p10"], e["p90"]], color=c, lw=0.75, solid_capstyle="butt", zorder=2)
        ax.plot([x], [e["median"]], marker=m, ms=3.8 if m != "D" else 3.3, color=c, mfc=c, mec="white", mew=0.5,
                zorder=3, ls="none")

    for ax, series in ((axl, series_l), (axr, series_r)):
        for key, c, m, dx in series:
            pts = [(xs[k] + dx, nec[key.format(k=k)]) for k in ks]
            ax.plot([p[0] for p in pts], [p[1]["median"] for p in pts], color=c, lw=0.7, zorder=1)
            for (x, e), k in zip(pts, ks):
                point(ax, x, e, c, m)
                plotted.append((key.format(k=k), e))
    emis = {"win": pa["emis_top16_win"], "suf": pa["emis_top16_suf"]}
    point(axl, xs[16] + DX["emis"], emis["win"], EMISSION, "D")
    point(axr, xs[16] + 0.14, emis["suf"], EMISSION, "D")
    plotted += [("emis_top16_win", emis["win"]), ("emis_top16_suf", emis["suf"])]
    for ax, head in ((axl, "prose positions"), (axr, "suffix")):
        ax.set_ylim(*YL)
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
        ax.axhline(1, color=GRID, lw=0.7, zorder=0)
        ax.text(0.5, 1.02, head, transform=ax.transAxes, ha="center", va="bottom")
    axl.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    axr.set_yticks([0, 0.5, 1, 1.5, 2], [])
    axr.spines["left"].set_color(GRID)
    axl.set_ylabel("forced margin removed", labelpad=2)
    fig.text((X0 + (WL + G + WR) / 2) / W, 0.13 / H, "set size k", ha="center", va="bottom")
    fig.text(2.40 / W, LETTER_Y / H, "b", fontsize=8.5, fontweight="bold", ha="left", va="top")

    print("\n== panel b: locus necessity (median over notes of per-note means; p10-p90 over notes) ==")
    for key, e in plotted:
        print(f"   {key:18s} {e['median']:+.4f}  p10 {e['p10']:+.4f}  p90 {e['p90']:+.4f}  "
              f"notes {e.get('n', e.get('n_notes'))}")
    for key, e in plotted:
        wm, ws = WALK_NEC[key]
        src = "§7.5 pass B" if not key.startswith("emis") else "§7.5 pass A (k = 16)"
        ck.add("b", f"{key} median", e["median"], "+.2f", wm, src)
        if ws is not None:
            ck.add("b", f"{key} p10–p90", f"{e['p10']:.2f}–{e['p90']:.2f}", "", ws, src)
        elif key in LOG_SPREAD:
            ck.add("b", f"{key} p10–p90", f"{e['p10']:.2f}–{e['p90']:.2f}", "", LOG_SPREAD[key], "LOCUS_SETS.log")
        else:
            ck.add("b", f"{key} p10–p90 (locus.json only)", f"{e['p10']:.2f}–{e['p90']:.2f}", "", None,
                   "not printed anywhere")
    for k, ref in zip(ks, ("100/100", "100/100", "99/100")):
        w, nn = nec[f"sign_k{k}"]["prose_gt_rand_win"]
        ck.add("caption", f"notes prose-time > random, k = {k}", f"{w}/{nn}", "", ref, "§7.5 pass B")
    ov = L["rankings"]["win_all"]["overlap_emission"]
    ck.add("caption", "prose-time top-8 overlap with emission top-8", f"{ov['8']}", "", "0", "§7.5")


# ------------------------------------------------------------------------------------------ panel c
def panel_c(fig, S, ck):
    R = S["read"]["locus"]
    CATS = (("note", "note"), ("region", "region"), ("prose", "prose"))
    X0, PW, XMAX = 4.58, 0.57, 0.6
    ax = axes_in(fig, X0, Y0, PW, PH)
    y, yt, rows = 0.0, [], []
    for key, name in CATS:
        y0 = y
        for g, _, c, _ in GROUPS:
            rows.append((key, g, y, R[g][key], c))
            y += 1
        yt.append(((y0 + y - 1) / 2, name))
        y += 0.7
    ax.set_ylim(y - 0.7 - 0.5, -0.5)
    ax.set_xlim(0, XMAX)
    for key, g, yy, v, c in rows:
        ax.barh(yy, v, height=0.72, color=c, lw=0)
        txt = f"{v:.3f}" if key == "region" else f"{v:.2f}"
        if key == "region":
            txt += f", lift {R[g]['lift']:.1f}"
        ax.text(v + 0.015, yy, txt, ha="left", va="center")
    ax.set_yticks([t for t, _ in yt], [n for _, n in yt])
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.text((X0 + 0.34) / W, 0.03 / H, "share of attention\nat the locus token", ha="center", va="bottom",
             linespacing=1.05)
    fig.text((X0 - 0.44) / W, LETTER_Y / H, "c", fontsize=8.5, fontweight="bold", ha="left", va="top")

    print("\n== panel c: attention at the locus token (mean over loci; lift median) ==")
    print(f"   {'group':14s} {'note':>6s} {'region':>7s} {'prose':>6s} {'lift':>5s}")
    for g, *_ in GROUPS:
        print(f"   {g:14s} {R[g]['note']:6.3f} {R[g]['region']:7.3f} {R[g]['prose']:6.3f} {R[g]['lift']:5.2f}")
    for g, *_ in GROUPS:
        wr, wn, wp, wl = WALK_READ[g]
        ck.add("c", f"{g} on note", R[g]["note"], ".3f", wn, "§7.5 table")
        ck.add("c", f"{g} on note (shown)", R[g]["note"], ".2f", f"{float(wn):.2f}", "§7.5 table")
        ck.add("c", f"{g} on region (shown)", R[g]["region"], ".3f", wr, "§7.5 table")
        ck.add("c", f"{g} on prose", R[g]["prose"], ".3f", wp, "§7.5 table")
        ck.add("c", f"{g} on prose (shown)", R[g]["prose"], ".2f", f"{float(wp):.2f}", "§7.5 table")
        ck.add("c", f"{g} region lift (shown)", R[g]["lift"], ".1f", wl, "§7.5 table")
    w, nn = S["read"]["locus"]["sign_region"]
    ck.add("caption", "prose-time region share > random, notes", f"{w}/{nn}", "", "84/100", "§7.5")


def legend(fig):
    labels = {"prose_top": "prose-time set", "emission_top": "emission set (k = 16)",
              "prose_bottom": "prose-time bottom", "random": "random"}
    handles = [Line2D([], [], color=c, marker=m, ls="none", ms=3.8 if m != "D" else 3.3, mec="white", mew=0.5,
                      label=labels[g]) for g, _, c, m in GROUPS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=4, frameon=False,
               handletextpad=0.15, columnspacing=1.0, borderaxespad=0.15, fontsize=7)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="the HD-001 artifact directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output PDF")
    ap.add_argument("--png", type=Path, default=None, help="also write a 300-dpi PNG preview here")
    args = ap.parse_args()
    art = args.artifacts
    L = json.loads((art / "locus.json").read_text())
    S = json.loads((art / "locus_sets.json").read_text())
    panel_doc = json.loads((art / "read_locus_panel.json").read_text())
    sets_locus = json.loads((art / "head_sets_locus.json").read_text())
    sets = json.loads((art / "head_sets_contrast.json").read_text())
    # the read panel's groups are the sets the walkthrough names
    lab = dict(zip(panel_doc["panel"], panel_doc["labels"]))
    grp = {g: [lab[h] for h in hs] for g, hs in panel_doc["groups"].items()}
    assert grp["prose_top"] == sets_locus["P1_locus"]["top"]["16"], "read panel prose_top != P1_locus top-16"
    assert grp["emission_top"] == sets["P1"]["ranking_contrast"][:16], "read panel emission_top != P1 top-16"
    assert list(BINS) == [8, 16, 40]
    fam = style()
    print(f"fig_locus: artifacts {art}; font {fam}; region = {REGION}")
    print(f"prose-time top-8: {', '.join(sets_locus['P1_locus']['top']['8'])}")
    ck = Checks()
    fig = plt.figure(figsize=(W, H))
    panel_a(fig, L, ck)
    panel_b(fig, L, S, ck)
    panel_c(fig, S, ck)
    legend(fig)
    over = canvas_overflow(fig)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={"Creator": "scripts/fig_locus.py", "Producer": None, "CreationDate": None})
    print(f"\nwrote {args.out}")
    if args.png:
        fig.savefig(args.png, dpi=300)
        print(f"wrote {args.png}")
    bad = ck.report(KNOWN)
    print("canvas: every text inside the figure" if not over else f"canvas: TEXT OUTSIDE THE FIGURE: {over}")
    return 1 if bad or over else 0


if __name__ == "__main__":
    raise SystemExit(main())
