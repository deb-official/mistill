"""M2 / M3 / M5 across arms (DT-001 §6), as the paper-facing table.

The three read-side mechanism-recovery metrics are not computed here: they are the HD passes
pointed at each trained checkpoint with THAT ARM'S OWN head sets, which is the answer to the
circularity objection -- the loss matched a pooled target on the teacher's heads, and these
numbers are read on heads the student's own attribution ranked.

  M2  region lift      artifacts/M4-<arm>/readside.json -- the median lift of the arm's top
                       P1 heads' attention onto the emitted chapter's inventory lines over the
                       block prior, with the random-head group beside it. A lift of 3 means
                       nothing without the random control, so both are always printed, plus the
                       per-note sign test (on how many notes top > random).
  M3  loop-back        the same file, P2C -- the share of the top P2C heads' attention that
                       lands on EARLIER MENTIONS OF THE NEAR-MISS (`trace_sibling`) against the
                       share on the code's own earlier mentions (`trace_self`). The paper's
                       loop-back term is this contrast (LOGBOOK decision 2026-09-13), and the
                       single head that carries it is reported by name.
  M5  locus distance   artifacts/M4-<arm>/locus.json -- the median number of tokens before
                       the letter at which the forced margin is already decided, with the share
                       of mentions decided at q, inside the window, or inherited from an
                       earlier code.

Both live in the arm's M4 directory because that is where pass-1 attribution for the 20 test
notes already is, and read_side.py / prose_locus.py enumerate notes from it (slurm/m2m3m5_chain.sh).
The arms' head sets come from HD-S-<arm>, ranked on the 100 val traces: heads selected on val,
behaviour measured on test.

Teacher reference is HD-002 / its own locus.json -- as in read_m4.py -- so every arm is read
against the mechanism measured where the distillation targets came from. Note that the teacher
row is on the 100 val traces where HD-002 ran, not the 20 test notes; the comparison is between
arms, with the teacher as the reference point it was measured at.

  python scripts/read_mech.py --artifacts artifacts [--teacher artifacts/HD-002] [--markdown]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

KINDS = {"M2": ("P1", "top_P1"), "M3": ("P2C", "top_P2C")}


def load_readside(p: Path):
    f = p / "readside.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    n = max((j[k].get("n_notes", 0) for k in ("P1", "P2", "P2C") if k in j), default=0)
    return j if n else None               # a zero-note readout is not a result, whatever it writes


def load_locus(p: Path):
    f = p / "locus.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    return j if j.get("n_notes") else None


def group(j, kind, name):
    try:
        return j[kind]["groups"][name]
    except (KeyError, TypeError):
        return None


def m2(j, kind="P1"):
    """(lift of the top heads of `kind`, lift of random heads, notes where top > random, n_notes).
    P1 is DT-000's pre-registered column; DT-001 §6 makes its claim at P2C, so both are printed."""
    top, rnd = group(j, kind, f"top_{kind}"), group(j, kind, "random")
    if not top or not rnd:
        return None
    w = j[kind]["groups"].get("lift_top_gt_random") or [None, None]
    return top["lift_median"], rnd["lift_median"], w[0], w[1]


def m3(j):
    """(group share on the near-miss's earlier mentions, on the code's own, the random control,
    and the single head with the largest near-miss share)."""
    top, rnd = group(j, "P2C", "top_P2C"), group(j, "P2C", "random")
    if not top or not rnd:
        return None
    heads = j["P2C"].get("heads", {})
    best = max(heads.items(), key=lambda kv: kv[1]["shares"].get("trace_sibling", 0), default=(None, None))
    return (top["shares"].get("trace_sibling"), top["shares"].get("trace_self"),
            rnd["shares"].get("trace_sibling"),
            (best[0], best[1]["shares"]["trace_sibling"], best[1]["shares"]["trace_self"]) if best[0] else None)


def m5(j):
    c = (j.get("categories") or {}).get("all")
    if not c:
        return None
    return c.get("d_median"), c.get("d_p10_p90"), c.get("at_q"), c.get("window"), c.get("inherited"), c.get("n")


def fmt(v, dec=3):
    return "—" if v is None else f"{v:.{dec}f}"


def sign_p(w, n):
    """Two-sided sign test, the same one read_readout.py uses for top-vs-random."""
    from math import comb
    if not n:
        return float("nan")
    return min(1.0, 2 * sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n)


def cp_ci(w, n, alpha=0.05):
    """Clopper-Pearson interval on the per-note win rate.

    The p-value alone hides how little a small note count can say: at n = 20 a 11/20 split has a
    95% interval of [0.32, 0.77], which contains the effect sizes this table elsewhere calls
    significant -- so a non-significant row there is no evidence either way, not evidence of no
    difference. The interval is printed beside every comparison for that reason."""
    from math import comb
    if not n:
        return float("nan"), float("nan")

    def cdf(k, pr):
        return sum(comb(n, i) * pr ** i * (1 - pr) ** (n - i) for i in range(0, k + 1))

    def bisect(f):
        a, b = 1e-12, 1 - 1e-12
        for _ in range(100):
            m = (a + b) / 2
            if f(a) * f(m) <= 0:
                b = m
            else:
                a = m
        return (a + b) / 2

    lo = 0.0 if w == 0 else bisect(lambda pr: 1 - cdf(w - 1, pr) - alpha / 2)
    hi = 1.0 if w == n else bisect(lambda pr: cdf(w, pr) - alpha / 2)
    return lo, hi


def paired(root, arms, prefix, kind="P1"):
    """Arm-vs-arm M2, paired on the SAME notes. The per-arm lift in the main table is a median
    over notes with its random control, which says whether an arm's heads beat chance -- it does
    not say whether one arm beats another, because the notes vary far more than the arms do.
    Only comparisons within a student are made (the random floor differs by student, and so does
    the note-level scale)."""
    import itertools
    out = []
    for a, b in itertools.combinations(arms, 2):
        if a.split("__")[0] != b.split("__")[0]:
            continue
        xs = []
        for arm in (a, b):
            j = load_readside(root / f"{prefix}{arm}")
            g = group(j, kind, f"top_{kind}") if j else None
            xs.append((g or {}).get("per_note_lift"))
        x, y = xs
        if not x or not y or len(x) != len(y):
            continue
        d = [u - v for u, v in zip(x, y)]
        w = sum(1 for t in d if t > 0)
        med = sorted(d)[len(d) // 2]
        lo, hi = cp_ci(len(d) - w, len(d))                  # win rate of b over a
        out.append((a, b, med, w, len(d), sign_p(max(w, len(d) - w), len(d)), lo, hi))
    return out


def n_notes(j):
    return max((j[k].get("n_notes", 0) for k in ("P1", "P2", "P2C") if k in j), default=0) if j else 0


def row(name, rs, lc):
    a = m2(rs) if rs else None
    a2 = m2(rs, "P2C") if rs else None
    b = m3(rs) if rs else None
    c = m5(lc) if lc else None
    # The note count is printed per arm on purpose: these files are overwritten in place when a
    # pass is re-run over more notes, so a stale readout is indistinguishable from a fresh one
    # unless the count is on the table. Rows read on different note counts are not comparable.
    cells = [name, str(n_notes(rs) or "—")]
    cells.append((f"{fmt(a[0], 2)} ({fmt(a[1], 2)})" + (f", {a[2]}/{a[3]}" if a[2] is not None else "")) if a else "—")
    cells.append((f"{fmt(a2[0], 2)} ({fmt(a2[1], 2)})" + (f", {a2[2]}/{a2[3]}" if a2[2] is not None else "")) if a2 else "—")
    cells.append(f"{fmt(b[0])} / {fmt(b[1])} ({fmt(b[2])})" if b else "—")
    cells.append((f"{b[3][0]} {fmt(b[3][1])}/{fmt(b[3][2])}" if b and b[3] else "—"))
    cells.append((f"{c[0]:.0f} [{c[1][0]:.0f}, {c[1][1]:.0f}]" if c and c[1] else (f"{c[0]:.0f}" if c else "—")))
    cells.append(f"{fmt(c[2], 2)} / {fmt(c[3], 2)} / {fmt(c[4], 2)}" if c else "—")
    return cells


HEAD = ["arm", "notes", "M2 P1 lift top (rand), won", "M2 P2C lift top (rand), won", "M3 P2C near-miss / own (rand)", "M3 top head: near-miss/own",
        "M5 locus median [p10, p90]", "M5 at q / window / inherited"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--teacher", default="", help="HD-002 dir, for the teacher reference row")
    ap.add_argument("--teacher-locus", default="", help="default: the same dir as --teacher")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--order", default="", help="comma-separated arm names, in table order; default: every HD-S-* found")
    ap.add_argument("--prefix", default="M4-", help="artifacts/<prefix><arm>/ holds readside.json and locus.json")
    ap.add_argument("--paired", action="store_true", help="also print arm-vs-arm M2 on the same notes (within a student)")
    ap.add_argument("--paired-kinds", default="P1,P2C", help="phases for the paired M2 tables")
    args = ap.parse_args()
    root = Path(args.artifacts)

    rows, missing = [], []
    if args.teacher:
        t = Path(args.teacher)
        tl = Path(args.teacher_locus) if args.teacher_locus else t
        rows.append(row("teacher (HD-002)", load_readside(t), load_locus(tl)))
    arms = [a.strip() for a in args.order.split(",") if a.strip()]
    if not arms:
        arms = sorted(p.name[len(args.prefix):] for p in root.glob(f"{args.prefix}*") if p.is_dir())
    for a in arms:
        rs, lc = load_readside(root / f"{args.prefix}{a}"), load_locus(root / f"{args.prefix}{a}")
        if rs is None and lc is None:
            missing.append(a); continue
        rows.append(row(a, rs, lc))

    if args.markdown:
        print("| " + " | ".join(HEAD) + " |")
        print("|" + "|".join("---" for _ in HEAD) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(str(r[i])) for r in [HEAD] + rows) for i in range(len(HEAD))]
        for r in [HEAD] + rows:
            print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))
    counts = {n_notes(load_readside(root / f"{args.prefix}{a}")) for a in arms if a not in missing}
    if len(counts) > 1:
        print(f"\n** WARNING: arms were read on DIFFERENT note counts {sorted(counts)} -- the rows\n"
              f"   above are not comparable until every arm is re-read on the same notes.")
    if args.paired:
      for kind in [k.strip() for k in args.paired_kinds.split(",") if k.strip()]:
        rows2 = paired(root, [a for a in arms if a not in missing], args.prefix, kind)
        print(f"\n**M2 at {kind}, arm vs arm, paired on the same notes** (sign test on the per-note lift of the "
              f"arm's own top-16 {kind} heads; within a student only).\n")
        if args.markdown:
            print("| comparison | median Δ lift | notes higher | sign p | 95% CI on the win rate |")
            print("|---|---|---|---|---|")
        for a, b, med, w, n, pv, lo, hi in rows2:
            line = (f"| {b} − {a} | {-med:+.3f} | {n - w}/{n} | {pv:.3f} | [{lo:.2f}, {hi:.2f}] |" if args.markdown
                    else f"  {b:30s} − {a:30s}  median {-med:+.3f}  higher on {n - w}/{n}  p={pv:.3f}  CI [{lo:.2f}, {hi:.2f}]")
            print(line)
    if missing:
        print(f"\n(no read-side or locus artifacts yet: {', '.join(missing)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
