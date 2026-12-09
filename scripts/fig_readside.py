#!/usr/bin/env python3
"""Figure 2 of the paper (R-C5): what the causal heads read at the decision token.

Reads the HD-001 read-side readout (aggregate statistics only -- head names, public ICD structure
and numbers; no note or trace text) and draws two panels:

  a  P1 (chapter letter) events. The global P1 top-8 heads (the emission set's top-8, ranked by
     I_c in head_sets_contrast.json), grouped into the two read-side families of
     WALKTHROUGH/CHARACTERIZATION.md §7.4, with the 16-head random panel as the reference row.
     Three columns give the share of the head's attention at the letter token on
       region  the emitted chapter's inventory lines: the region categories of
               scripts/read_readout.py (own line + category siblings + rest of the chapter + the
               named sibling's line, which is empty at P1), summed over the per-category medians
               over notes -- the "on region" convention of §7.4 (readside.json stores the medians
               per category, not the median of the per-note sum);
       prose   category `trace_prose` (the reasoning written so far);
       note    category `note`;
     and two text columns give the head's region lift (median over notes; random panel: the
     group's median lift) and r, the Pearson correlation across the head's 2,064 events between
     its region share and its importance at the event (readside.json `r_share_imp`).
  b  P2C (contrastive) events. L30H11 and L38H39, the contrastive-specific heads: share of
     attention on the earlier mentions of the near-miss (N, `trace_sibling`) and of the code
     itself (S, `trace_self`), medians over the 92 notes with P2C events; random panel = the
     random group's shares (mean over its 16 heads per note, median over notes).

Nothing is re-estimated here: every value is read from the readers' JSON (read_readout.py wrote
readside.json; read_side.py wrote read_panel.json; the attribution readout wrote
head_sets_contrast.json). The only arithmetic is the region sum above.

Uncertainty. readside.json keeps per-head values as medians over notes, without the per-note
values, so no error bars are drawn. The per-note sign counts annotated in panel b (N > S on
91/92 notes, N above the random panel on 92/92) need the per-note read.npz, which exist only on
the clusters; they are constants below (NOTE_COUNTS), recorded with the read-side run
(LOGBOOK.md, "HD-001 read-side results", item 4; WALKTHROUGH §7.4), and the check table marks
them as such.

Output: a vector PDF sized for the paper's text width (5.5 x 2.2 in), Okabe-Ito colours shared with
fig_locus.py (emission set blue, random panel grey; the contrastive set green), 7-pt text, no
title. Every plotted number is printed; a check table compares each against the number the
walkthrough reports (or, where §7.4 is silent, the readout log READSIDE.log). Two §7.4 entries
differ from the reader's value in the second decimal by double rounding; they are listed in
KNOWN with the explanation and printed on every run. The run exits 1 on any other mismatch, or
if any text or axes falls outside the canvas.

usage: python scripts/fig_readside.py [--artifacts DIR] [--out PDF] [--png PNG]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib import font_manager                              # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = REPO / "artifacts" / "HD-001"
DEFAULT_OUT = REPO.parents[1] / "drafts" / "stamp" / "figures" / "fig_readside.pdf"   # the paper checkout

# ---------------------------------------------------------------- colours (shared with fig_locus.py)
EMISSION = "#0072B2"          # Okabe-Ito blue: the emission set (P1 global ranking at the code token)
RANDOM = "#BBBBBB"            # neutral grey: the random panel
CONTRAST = "#009E73"          # Okabe-Ito bluish green: the contrastive (P2C) set
CONTRAST_LIGHT = "#A6DDCE"    # the same green at 35% on white: S bars of the contrastive heads
RANDOM_LIGHT = "#E3E3E3"      # the random grey, lighter: the random panel's S bar
INK, MUTED, GRID = "#222222", "#555555", "#E6E6E6"

W, H = 5.5, 2.2               # inches: the paper's text width, one row
Y0, PH = 0.42, 1.46           # plot band shared by both panels (inches from the bottom, height)
K = 8                         # the global P1 top-8 (heads 4-8 carry §6.4's knock-in jump; 16 rows do not fit a row)

# read_readout.py, main(): region = own line + category siblings + rest of the chapter + named sibling's line
REGION = ("blk_self_line", "blk_same_category", "blk_same_chapter", "blk_sibling_line")
# the two families of §7.4 (its "family" column); every top-K head must fall in one of them
FAMILIES = (("region\nreaders", ("L26H36", "L28H21", "L26H37", "L26H18", "L24H1")),
            ("prose\nreaders", ("L39H38", "L39H13", "L38H24", "L27H11", "L27H13", "L39H29")))
P2C_HEADS = ("L30H11", "L38H39")
# Per-note sign counts for panel b: computed on the clusters from the per-note read.npz on
# 2026-09-13 (LOGBOOK.md, "HD-001 read-side results", item 4; WALKTHROUGH §7.4 table). Not
# recomputable from the local artifacts, which hold the medians only.
NOTE_COUNTS = {"L30H11": (("N > S", 91, 92), ("N > random", 92, 92)),
               "L38H39": (("N > S", 92, 92),)}

# Walkthrough (WALKTHROUGH/CHARACTERIZATION.md §7.4) numbers, verbatim; where §7.4 does not
# report a plotted value, the readout log's printed value (READSIDE.log) is the reference.
WALK = {  # head: (on region, on prose, lift, r)
    "L26H36": ("0.47", "0.03", "9.4", "+0.44"), "L28H21": ("0.45", "0.01", "9.1", "+0.35"),
    "L26H37": ("0.17", "0.35", "8.7", "+0.29"), "L39H38": ("0.00", "0.84", "1.1", "+0.06"),
    "L39H13": ("0.01", "0.73", "1.2", "−0.10"), "L38H24": ("0.01", "0.79", "1.0", "−0.12"),
    "L27H11": ("0.00", "0.78", "2.5", "−0.01"), "L27H13": ("0.02", "0.52", "0.5", "−0.08")}
LOG_NOTE = {"L26H36": "0.042", "L28H21": "0.005", "L26H37": "0.230", "L39H38": "0.027",   # READSIDE.log, P1
            "L39H13": "0.013", "L38H24": "0.006", "L27H11": "0.076", "L27H13": "0.031"}   # per-head `note`
LOG_3DP = {"L39H13 on region": "0.005", "L26H37 on prose": "0.345"}   # READSIDE.log (region: 0.000+0.000+0.005)
WALK_P2C = {"L30H11": ("0.33", "0.13"), "L38H39": ("0.14", "0.02")}                        # §7.4 table: N, S
# Mismatches investigated and explained (printed on every run, not counted as failures). The
# reader's value is authoritative; the walkthrough entry is the reader's value rounded twice.
KNOWN = {
    "L39H13 on region": "§7.4 prints 0.01: READSIDE.log's per-category medians 0.000 + 0.000 + 0.005 were summed "
                        "and the 0.005 rounded up; the reader's sum is 0.00497, i.e. 0.00 at 2 dp (0.005 at 3 dp)",
    "L26H37 on prose": "§7.4 prints 0.35: READSIDE.log's 0.345 rounded again; the reader's median is 0.34488, "
                       "i.e. 0.34 at 2 dp (0.345 at 3 dp)",
}


def style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fam, "DejaVu Sans"], "font.size": 7,
        "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 2, "axes.edgecolor": MUTED, "xtick.color": MUTED,
        "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    return fam


def axes_in(fig, x0, y0, w, h):
    """An axes placed in inches from the figure's lower-left corner."""
    return fig.add_axes((x0 / W, y0 / H, w / W, h / H))


def canvas_overflow(fig):
    """Every visible text whose extent leaves the canvas (the PDF would clip it)."""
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
    """(panel, element, value, shown, reference, source): shown = the value at the reference's precision."""

    def __init__(self):
        self.rows = []

    def add(self, panel, element, value, fmt, ref, source):
        shown = value if isinstance(value, str) else format(value, fmt)
        self.rows.append((panel, element, value, shown, ref, source))

    @staticmethod
    def _norm(s):
        return "".join(s.replace("−", "-").replace("+", "").replace(",", "").split())

    def report(self, known):
        print("\n== check table: every plotted value vs the walkthrough (or the readout log where the walkthrough is silent) ==")
        print(f"{'panel':5s} {'element':46s} {'value':>8s} {'shown':>7s} {'reference':>9s}  {'source':30s} match")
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
            print(f"{panel:5s} {el:46s} {vs:>8s} {shown:>7s} {ref or '-':>9s}  {src:30s} {m}")
        bad = n - ok - expl
        print(f"{ok}/{n} match; {expl} explained discrepancies; {bad} unexplained mismatches")
        for s in notes:
            print(s)
        return bad


def region_share(shares):
    return sum(shares[c] for c in REGION)


def bar_label(ax, y, v, text, xmax, light=False, inside_min=0.3):
    """Value at the bar end: inside in white when the bar is long and dark enough, else just outside."""
    if v >= inside_min and not light:
        ax.text(v - 0.015 * xmax, y, text, ha="right", va="center", color="white")
    else:
        ax.text(v + 0.02 * xmax, y, text, ha="left", va="center", color=INK)


def panel_a(fig, rs, sets, panel_doc, ck):
    P1 = rs["P1"]
    heads = P1["heads"]
    top = sets["P1"]["ranking_contrast"][:K]
    lab = dict(zip(panel_doc["panel"], panel_doc["labels"]))
    assert [lab[h] for h in panel_doc["groups"]["top_P1"][:K]] == top, "read panel's top_P1 != the global P1 ranking"
    fam_of = {h: name for name, hs in FAMILIES for h in hs}
    missing = [h for h in top if h not in fam_of]
    assert not missing, f"top-{K} heads without a §7.4 family: {missing}"

    # rows, top to bottom: each family in rank order, then the random panel
    GAP = 0.6
    y, ys, spans = 0.0, {}, []
    for name, _ in FAMILIES:
        members = [h for h in top if fam_of[h] == name]
        if members:
            y0 = y
            for h in members:
                ys[h] = y
                y += 1
            spans.append((name, y0, y - 1))
            y += GAP
    ys["random"] = y
    ylim = (y + 0.5, -0.5)

    vals = {}
    for h in top:
        s = heads[h]["shares"]
        vals[h] = {"region": region_share(s), "prose": s["trace_prose"], "note": s["note"],
                   "lift": heads[h]["lift"], "r": heads[h]["r_share_imp"], "I_c": heads[h]["I_c"]}
    g = P1["groups"]["random"]
    vals["random"] = {"region": region_share(g["shares"]), "prose": g["shares"]["trace_prose"],
                      "note": g["shares"]["note"], "lift": g["lift_median"], "r": None, "I_c": None}

    COLS = (("region", "region"), ("prose", "reasoning\nprose"), ("note", "note"))
    X_COL, CW, CG, XMAX = 0.68, 0.52, 0.08, 0.9
    col_axes = []
    for i, (key, header) in enumerate(COLS):
        ax = axes_in(fig, X_COL + i * (CW + CG), Y0, CW, PH)
        col_axes.append(ax)
        ax.set_ylim(*ylim)
        ax.set_xlim(0, XMAX)
        ax.set_xticks([0, 0.4, 0.8], ["0", "0.4", "0.8"])
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for h, yy in ys.items():
            ax.barh(yy, vals[h][key], height=0.64, color=RANDOM if h == "random" else EMISSION, lw=0)
        ax.text(0, 1.02, header, transform=ax.transAxes, ha="left", va="bottom", linespacing=1.05)
        if i == 0:
            ax.set_yticks(list(ys.values()), [("random-16" if h == "random" else h) for h in ys])
        else:
            ax.set_yticks([])
    # selective value labels: the family-defining shares and the random reference
    labelled = {"region": ("L26H36", "L28H21", "random"), "prose": ("L39H38", "random")}
    for i, (key, _) in enumerate(COLS):
        for h in labelled.get(key, ()):
            bar_label(col_axes[i], ys[h], vals[h][key], f"{vals[h][key]:.2f}", XMAX, light=(h == "random"))
    fig.text((X_COL + (3 * CW + 2 * CG) / 2) / W, 0.08 / H, "share of the head's attention at the chapter letter",
             ha="center", va="bottom")

    # text columns: lift and r
    tax = axes_in(fig, X_COL + 3 * CW + 2 * CG + 0.04, Y0, 0.56, PH)
    tax.set_ylim(*ylim)
    tax.set_xlim(0, 1)
    tax.axis("off")
    tax.text(0.36, 1.02, "lift", transform=tax.transAxes, ha="right", va="bottom")
    tax.text(0.93, 1.02, "r", transform=tax.transAxes, ha="right", va="bottom", style="italic")
    for h, yy in ys.items():
        v = vals[h]
        tax.text(0.36, yy, f"{v['lift']:.1f}", ha="right", va="center")
        tax.text(0.93, yy, "–" if v["r"] is None else f"{v['r']:+.2f}".replace("-", "−"), ha="right", va="center",
                 color=MUTED if v["r"] is None else INK)

    # family brackets
    fax = axes_in(fig, 0.02, Y0, 0.24, PH)
    fax.set_ylim(*ylim)
    fax.set_xlim(0, 1)
    fax.axis("off")
    for name, a, b in spans:
        fax.plot([0.95, 0.95], [a - 0.32, b + 0.32], color=MUTED, lw=0.6, solid_capstyle="butt")
        fax.text(0.42, (a + b) / 2, name, rotation=90, ha="center", va="center", linespacing=1.0)
    fig.text(0.02 / W, (H - 0.02) / H, "a", fontsize=8.5, fontweight="bold", ha="left", va="top")

    # printed values and checks
    print(f"== panel a: P1 events ({P1['n_events']} over {P1['n_notes']} notes), global P1 top-{K} + random-16 ==")
    print(f"{'row':10s} {'family':16s} {'I_c':>6s} {'region':>7s} {'prose':>6s} {'note':>6s} {'lift':>6s} {'r':>7s}")
    for h in ys:
        v = vals[h]
        fam = "reference" if h == "random" else fam_of[h].replace("\n", " ")
        ic = "-" if v["I_c"] is None else f"{v['I_c']:.3f}"
        r = "-" if v["r"] is None else f"{v['r']:+.3f}"
        print(f"{h:10s} {fam:16s} {ic:>6s} {v['region']:7.3f} {v['prose']:6.3f} {v['note']:6.3f} {v['lift']:6.2f} {r:>7s}")
    for h in top:
        wr, wp, wl, wrr = WALK[h]
        v = vals[h]
        ck.add("a", f"{h} on region", v["region"], ".2f", wr, "§7.4 per-head table")
        if f"{h} on region" in LOG_3DP:
            ck.add("a", f"{h} on region (3 dp)", v["region"], ".3f", LOG_3DP[f"{h} on region"], "READSIDE.log (sum)")
        ck.add("a", f"{h} on prose", v["prose"], ".2f", wp, "§7.4 per-head table")
        if f"{h} on prose" in LOG_3DP:
            ck.add("a", f"{h} on prose (3 dp)", v["prose"], ".3f", LOG_3DP[f"{h} on prose"], "READSIDE.log")
        ck.add("a", f"{h} on note", v["note"], ".3f", LOG_NOTE[h], "READSIDE.log")
        if h == "L26H37":
            ck.add("a", f"{h} on note ('+0.23 note')", v["note"], ".2f", "0.23", "§7.4 per-head table")
        ck.add("a", f"{h} lift (shown)", v["lift"], ".1f", wl, "§7.4 per-head table")
        ck.add("a", f"{h} r(region, importance) (shown)", v["r"], "+.2f", wrr, "§7.4 per-head table")
    v = vals["random"]
    ck.add("a", "random-16 on region", v["region"], ".2f", "0.03", "§7.4 ('the random panel 0.03')")
    ck.add("a", "random-16 on prose", v["prose"], ".3f", "0.380", "READSIDE.log (group row)")
    ck.add("a", "random-16 on note", v["note"], ".3f", "0.027", "READSIDE.log (group row)")
    ck.add("a", "random-16 lift", v["lift"], ".2f", "0.87", "§7.4 group table")
    ck.add("a", "random-16 lift (shown, 1 dp)", v["lift"], ".1f", "0.9", "§7.4 group table (0.87)")
    for key, hs in labelled.items():
        for h in hs:
            if h == "random":
                ref, src = {"region": ("0.03", "§7.4"), "prose": ("0.38", "READSIDE.log (0.380)")}[key]
            else:
                ref, src = WALK[h][0 if key == "region" else 1], "§7.4 per-head table"
            ck.add("a", f"label: {h} {key}", f"{vals[h][key]:.2f}", "", ref, src)


def panel_b(fig, rs, ck):
    P2C = rs["P2C"]
    heads = P2C["heads"]
    n_notes = P2C["n_notes"]
    for rows in NOTE_COUNTS.values():
        for _, _, n in rows:
            assert n == n_notes, f"NOTE_COUNTS denominator {n} != readside.json P2C n_notes {n_notes}"
    vals = {h: (heads[h]["shares"]["trace_sibling"], heads[h]["shares"]["trace_self"]) for h in P2C_HEADS}
    g = P2C["groups"]["random"]["shares"]
    vals["random"] = (g["trace_sibling"], g["trace_self"])

    # rows: per head its N bar, S bar and count lines; blocks separated by GAP
    TXT, GAP = 0.7, 0.8
    y, bars, texts, names = 0.0, [], [], []
    for h in (*P2C_HEADS, "random"):
        bars += [(h, "N", y, vals[h][0]), (h, "S", y + 1, vals[h][1])]
        names.append((h, y + 0.5))
        y += 1.5
        for label, w, n in NOTE_COUNTS.get(h, ()):
            texts.append((y + TXT / 2, f"{label} on {w}/{n} notes"))
            y += TXT
        y += GAP + 0.5
    ylim = (y - GAP - 0.5 + 0.0, -0.5)

    X0, PW, XMAX = 3.86, 1.30, 0.40
    ax = axes_in(fig, X0, Y0, PW, PH)
    ax.set_ylim(*ylim)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for h, which, yy, v in bars:
        if h == "random":
            c = RANDOM if which == "N" else RANDOM_LIGHT
        else:
            c = CONTRAST if which == "N" else CONTRAST_LIGHT
        ax.barh(yy, v, height=0.72, color=c, lw=0)
        ax.text(v + 0.006, yy, f"{v:.3f}" if h == "random" else f"{v:.2f}", ha="left", va="center")
    ax.set_yticks([yy for _, _, yy, _ in bars], [w for _, w, _, _ in bars])
    for yy, t in texts:
        ax.text(0.006, yy, t, ha="left", va="center", color=MUTED, style="italic")
    nax = axes_in(fig, X0 - 0.74, Y0, 0.52, PH)
    nax.set_ylim(*ylim)
    nax.set_xlim(0, 1)
    nax.axis("off")
    for h, yy in names:
        nax.text(1.0, yy, "random-16" if h == "random" else h, ha="right", va="center")
    ax.text(0, 1.02, "N  the near-miss's earlier mentions\nS  the code's own earlier mentions", transform=ax.transAxes,
            ha="left", va="bottom", linespacing=1.05)
    fig.text((X0 + PW / 2) / W, 0.08 / H, "share of attention at the\ncontrastive character", ha="center",
             va="bottom", linespacing=1.05)
    fig.text((X0 - 0.76) / W, (H - 0.02) / H, "b", fontsize=8.5, fontweight="bold", ha="left", va="top")

    print(f"\n== panel b: P2C events ({P2C['n_events']} over {n_notes} notes) ==")
    print(f"{'row':10s} {'N (near-miss earlier)':>22s} {'S (own earlier)':>16s} {'I_c':>6s}  notes")
    for h in (*P2C_HEADS, "random"):
        ic = "-" if h == "random" else f"{heads[h]['I_c']:.3f}"
        cnt = "; ".join(f"{l} {w}/{n}" for l, w, n in NOTE_COUNTS.get(h, ())) or "-"
        print(f"{h:10s} {vals[h][0]:22.4f} {vals[h][1]:16.4f} {ic:>6s}  {cnt}")
    print(f"(not plotted) L30H11 N / random-16 N = {vals['L30H11'][0] / vals['random'][0]:.1f} "
          f"(§0 / §7.4 say 'eighteen times', i.e. 0.33 / 0.018 from the rounded values)")
    for h in P2C_HEADS:
        ck.add("b", f"{h} on N (shown)", vals[h][0], ".2f", WALK_P2C[h][0], "§7.4 P2C table")
        ck.add("b", f"{h} on S (shown)", vals[h][1], ".2f", WALK_P2C[h][1], "§7.4 P2C table")
    ck.add("b", "random-16 on N (shown, 3 dp)", vals["random"][0], ".3f", "0.018", "§7.4 text / LOGBOOK")
    ck.add("b", "random-16 on N (2 dp)", vals["random"][0], ".2f", "0.02", "§7.4 P2C table")
    ck.add("b", "random-16 on S (shown, 3 dp)", vals["random"][1], ".3f", "0.009", "READSIDE.log (group row)")
    ck.add("b", "random-16 on S (2 dp)", vals["random"][1], ".2f", "0.01", "§7.4 P2C table")
    refs = {("L30H11", "N > S"): "91 / 92", ("L30H11", "N > random"): "92/92", ("L38H39", "N > S"): "92 / 92"}
    for h, rows in NOTE_COUNTS.items():
        for label, w, n in rows:
            ck.add("b", f"{h} {label} notes (constant)", f"{w}/{n}", "", refs[(h, label)], "§7.4 / LOGBOOK (cluster npz)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="the HD-001 artifact directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output PDF")
    ap.add_argument("--png", type=Path, default=None, help="also write a 300-dpi PNG preview here")
    args = ap.parse_args()
    art = args.artifacts
    rs = json.loads((art / "readside.json").read_text())
    panel_doc = json.loads((art / "read_panel.json").read_text())
    sets = json.loads((art / "head_sets_contrast.json").read_text())
    fam = style()
    print(f"fig_readside: artifacts {art}; font {fam}")
    ck = Checks()
    fig = plt.figure(figsize=(W, H))
    panel_a(fig, rs, sets, panel_doc, ck)
    panel_b(fig, rs, ck)
    over = canvas_overflow(fig)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={"Creator": "scripts/fig_readside.py", "Producer": None, "CreationDate": None})
    print(f"\nwrote {args.out}")
    if args.png:
        fig.savefig(args.png, dpi=300)
        print(f"wrote {args.png}")
    bad = ck.report(KNOWN)
    print("canvas: every text inside the figure" if not over else f"canvas: TEXT OUTSIDE THE FIGURE: {over}")
    return 1 if bad or over else 0


if __name__ == "__main__":
    raise SystemExit(main())
