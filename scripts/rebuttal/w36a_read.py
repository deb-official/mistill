#!/usr/bin/env python3
"""W3.6(a) reader: the four pre-registered criteria for the neutral-prompt control, each beside HD-001 on the same notes.

  1. ORIGINAL global sets: top-8 knock-in beats random-8 on >= 90% of notes, P1 and P2C   (KI-A-orig/faithfulness2.json)
  2. re-ranked global top-40 shares >= 20/40 with HD-001's, P1 and P2C                      (HD-A/head_sets_contrast.json)
  3. window-locus share of chapter mentions within 15 points of HD-001's on the same notes  (HD-A/locus.json)
  4. prose-time top-8 shares <= 2 heads with the emission top-8                            (HD-A/head_sets_locus.json)
plus coverage (think closed, answer valid, events per phase) against TR-006 on the same notes. The HD-001 baseline is
read from a 30-note symlink view of HD-001 with the standard readers (read_knockin.py, read_locus.py), built here.

  python scripts/rebuttal/w36a_read.py --art $D/artifacts --data $D/data/mimic4/tr006_w36a --out $D/artifacts/REBUTTAL/W3.6/w36a_read.json
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]          # repo root (this file is scripts/rebuttal/)


def view(src, notes, dst, files):
    dst.mkdir(parents=True, exist_ok=True)
    for n in notes:
        if not (dst / n).exists():
            (dst / n).symlink_to(src / n)
    for f in files:
        if (src / f).exists() and not (dst / f).exists():
            (dst / f).symlink_to(src / f)


def wins(f2, kind, k):
    c = f2[kind]
    w = c["wins_ki_global_vs_random"]
    w = w.get(str(k), w.get(k)) if isinstance(w, dict) else w
    if isinstance(w, (list, tuple)):
        w = w[0]
    return w, c["n_notes"]


def top(path, kind, k):
    return json.loads(Path(path).read_text())[kind]["ranking_contrast"][:k]


def window_share(locus_json):
    """read_locus.py stores categories as {"all": {"n": .., "window": fraction, ...}, "gold": {...}, ...}."""
    c = json.loads(Path(locus_json).read_text())["categories"]["all"]
    return float(c["window"]), {k: c[k] for k in ("n", "window", "at_q", "inherited", "probe_fail", "censored", "d_median") if k in c}


def coverage(run, notes):
    tc = av = 0; ntok = []
    for n in notes:
        r = json.loads((run / "examples" / n / "record.json").read_text())
        tc += bool(r.get("think_closed")); av += bool(r.get("answer_valid")); ntok.append(r.get("n_gen_tokens", 0))
    ntok.sort()
    return {"think_closed": tc, "answer_valid": av, "n": len(notes), "gen_tokens_median": ntok[len(ntok) // 2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    art, data = Path(args.art), Path(args.data)
    notes = [json.loads(l)["example_id"] for l in (data / "manifest.jsonl").read_text().splitlines()]
    hd, hdA, koA = art / "HD-001", art / "REBUTTAL/W3.6/HD-A", art / "REBUTTAL/W3.6/KI-A-orig"
    base = art / "REBUTTAL/W3.6/HD-001-view30"
    view(hd, notes, base, ["head_sets_contrast.json", "head_sets.json", "head_sets_locus.json"])
    py = sys.executable
    if not (base / "faithfulness2.json").exists():
        subprocess.run([py, str(HERE / "scripts/read_knockin.py"), "--run-dir", str(base), "--out", str(base / "faithfulness2.json")],
                       check=True, stdout=open(base / "KNOCKIN.log", "w"))
    if not (base / "locus.json").exists():
        subprocess.run([py, str(HERE / "scripts/read_locus.py"), "--run-dir", str(base), "--out", str(base / "locus.json"),
                        "--sets-out", str(base / "head_sets_locus.view.json")], check=True, stdout=open(base / "LOCUS.log", "w"))
    out = {"notes": notes, "criteria": {}}
    f2o = json.loads((koA / "faithfulness2.json").read_text()); f2b = json.loads((base / "faithfulness2.json").read_text())
    c1 = {}
    for kind in ("P1", "P2C"):
        w, n = wins(f2o, kind, 8); wb, nb = wins(f2b, kind, 8)
        c1[kind] = {"neutral_wins": w, "neutral_n": n, "neutral_frac": w / n, "hd001_wins": wb, "hd001_n": nb, "pass": w / n >= 0.9}
    out["criteria"]["1_original_sets_top8_beats_random"] = c1
    c2 = {}
    for kind in ("P1", "P2C"):
        a, b = set(top(hdA / "head_sets_contrast.json", kind, 40)), set(top(hd / "head_sets_contrast.json", kind, 40))
        c2[kind] = {"overlap40": len(a & b), "top8_neutral": top(hdA / "head_sets_contrast.json", kind, 8),
                    "top8_hd001": top(hd / "head_sets_contrast.json", kind, 8), "pass": len(a & b) >= 20}
    out["criteria"]["2_reranked_top40_overlap"] = c2
    sA, cA = window_share(hdA / "locus.json"); sB, cB = window_share(base / "locus.json")
    out["criteria"]["3_window_locus_share"] = {"neutral": sA, "hd001_same_notes": sB, "neutral_categories": cA,
                                              "hd001_categories": cB, "pass": abs(sA - sB) <= 0.15}
    p8 = set(json.loads((hdA / "head_sets_locus.json").read_text())["P1_locus"]["ranking_contrast"][:8])
    e8 = set(top(hdA / "head_sets_contrast.json", "P1", 8))
    out["criteria"]["4_prose_vs_emission_top8"] = {"shared": len(p8 & e8), "prose_top8": sorted(p8), "pass": len(p8 & e8) <= 2}
    out["coverage"] = {"neutral": coverage(art / "REBUTTAL/W3.6/TR-A", notes), "tr006_same_notes": coverage(art / "TR-006", notes)}
    out["branch"] = "A" if all(v["pass"] for v in (c1["P1"], c1["P2C"], c2["P1"], c2["P2C"],
                                                    out["criteria"]["3_window_locus_share"], out["criteria"]["4_prose_vs_emission_top8"])) else "B"
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "notes"}, indent=1))


if __name__ == "__main__":
    main()
