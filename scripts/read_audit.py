#!/usr/bin/env python3
"""W3.1 4c: read the P2C audit labels against the mechanism cells.

Joins audit_labels.csv (item_id,type,meaningful,notes; for the paper's audit, assigned by an AI assistant: App. C)
with audit_key.jsonl
(internal: note, event, codes, strata) and reports
  * label shares, raw and population-weighted (each stratum weighted by its population / sampled count), with
    Clopper-Pearson 95% intervals;
  * M1 per arm (eval/<arm>/margins.jsonl, per-event margins in events.jsonl order): fraction of positive P2C margins
    on verified rejections vs the other types, and by gold status / final-answer inclusion;
  * M4 per arm (M6-<arm>/<note>/patch2.jsonl, ki_global at --k vs corrupted / all-heads, events above the range gate):
    mean recovery on verified rejections vs the other types, on the knock-in's selected events (the same selection
    in every Qwen cell; events matched by (code, mention_index, char_index), never by line index).
Only aggregates are printed; nothing in the output identifies a note.

  python scripts/read_audit.py --audit artifacts/REBUTTAL/W3.1/audit --artifacts artifacts \
      --arms Qwen3-4B__mech__s0,Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__vanilla__s0,Qwen3-4B__base --out ...json
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_mech import cp_ci  # noqa: E402

TYPES = ("rejected alternative", "enumeration-list", "both endorsed", "other")


def norm_type(t):
    t = (t or "").strip().lower().replace("/", "-").replace("_", "-")
    for k in TYPES:
        if t.startswith(k.split()[0][:5]):
            return k
    return "other" if t else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--arms", default="Qwen3-4B__mech__s0,Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__vanilla__s0,Qwen3-4B__base")
    ap.add_argument("--prefix", default="M6-")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    aud, A = Path(args.audit), Path(args.artifacts)
    key = {x["item_id"]: x for x in map(json.loads, (aud / "audit_key.jsonl").read_text().splitlines())}
    labels = {}
    with open(aud / "audit_labels.csv") as f:
        for r in csv.DictReader(f):
            if r.get("item_id") in key and (r.get("type") or "").strip():
                labels[r["item_id"]] = {"type": norm_type(r["type"]), "meaningful": (r.get("meaningful") or "").strip().lower()[:3]}
    summ = json.loads((aud / "frame_summary.json").read_text())
    items = [{**key[i], **labels[i]} for i in labels]
    print(f"labeled items: {len(items)} of {len(key)}")
    if not items:
        return 1
    # ---- shares (raw and population-weighted by stratum)
    strat = lambda x: f"aligned={x['aligned_smol']},code_gold={x['code_gold']},code_in_answer={x['code_in_answer']}"
    wt = {}
    for s, v in summ["strata"].items():
        n_s = sum(1 for x in items if strat(x) == s)
        wt[s] = v["population"] / n_s if n_s else 0.0
    tot_w = sum(wt[strat(x)] for x in items)
    res = {"n_labeled": len(items), "type_share_raw": {}, "type_share_weighted": {}, "meaningful_share_raw": {}, "by_stratum": {}}
    print("\nlabel type              raw share [95% CI]      population-weighted")
    for t in TYPES:
        n = sum(1 for x in items if x["type"] == t); lo, hi = cp_ci(n, len(items))
        w = sum(wt[strat(x)] for x in items if x["type"] == t) / tot_w
        res["type_share_raw"][t] = [n, len(items), lo, hi]; res["type_share_weighted"][t] = w
        print(f"  {t:22s} {n:3d}/{len(items)} = {n / len(items):.3f} [{lo:.2f}, {hi:.2f}]   {w:.3f}")
    for m in ("yes", "no", "uns"):
        n = sum(1 for x in items if x["meaningful"] == m); res["meaningful_share_raw"][m] = [n, len(items)]
    print("  clinically meaningful: " + ", ".join(f"{m} {res['meaningful_share_raw'][m][0]}" for m in ("yes", "no", "uns")))
    for s in summ["strata"]:
        xs = [x for x in items if strat(x) == s]
        if xs:
            res["by_stratum"][s] = {t: sum(1 for x in xs if x["type"] == t) for t in TYPES}
            print(f"  {s}: " + ", ".join(f"{t.split()[0]} {res['by_stratum'][s][t]}" for t in TYPES) + f" (n {len(xs)})")
    # ---- per-arm reads
    res["arms"] = {}
    print(f"\narm                              M1 P2C frac>0: rejected / other (n)        M4 ki@{args.k} recovery: rejected / other (n)")
    for arm in args.arms.split(","):
        student = arm.split("__")[0]
        ev_dir = None
        for root in ("DT-001", "DT-000"):
            for name in (arm, f"{arm}__s0"):                          # the base cell is M6-<student>__base, its eval <student>__base__s0
                d = A / root / "eval" / name
                if (d / "margins.jsonl").exists():
                    ev_dir = d; break
            if ev_dir:
                break
        m1 = defaultdict(list); m4 = defaultdict(list)
        if ev_dir:
            marg = {r["example_id"]: r for r in map(json.loads, (ev_dir / "margins.jsonl").read_text().splitlines())}
        cell = A / f"{args.prefix}{arm}"
        for x in items:
            note = x["note"]; kk = (x["code"], x["mention_index"], x["char_index"])
            evf = cell / note / "events.jsonl"
            if not evf.exists():
                continue
            ev = [json.loads(l) for l in evf.read_text().splitlines()]
            p2c = [(i, e) for i, e in enumerate(ev) if e["kind"] == "P2C"]
            pos = next((j for j, (i, e) in enumerate(p2c) if (e["code"], e["mention_index"], e["char_index"]) == kk), None)
            if pos is None:
                continue
            ev_id = p2c[pos][0]
            grp = "rejected" if x["type"] == "rejected alternative" else "other"
            if ev_dir and note in marg and pos < len(marg[note]["margins"].get("P2C", [])):
                m1[grp].append(float(marg[note]["margins"]["P2C"][pos] > 0))
            pf = cell / note / "patch2.jsonl"
            if pf.exists():
                recs = [r for r in map(json.loads, pf.read_text().splitlines()) if r["event"] == ev_id]
                base = {r["config"]: r["margin"] for r in recs if "k" not in r}
                kc = {r["config"]: r["margin"] for r in recs if r.get("k") == args.k}
                if "corr" in base and "all" in base and "ki_global" in kc and (base["all"] - base["corr"]) > args.min_range:
                    m4[grp].append((kc["ki_global"] - base["corr"]) / (base["all"] - base["corr"]))
        f = lambda v: f"{np.mean(v):.3f}" if v else "  -  "
        res["arms"][arm] = {"m1": {g: [float(np.mean(v)), len(v)] for g, v in m1.items()}, "m4": {g: [float(np.mean(v)), len(v)] for g, v in m4.items()}}
        print(f"  {arm:30s} {f(m1['rejected'])} / {f(m1['other'])} ({len(m1['rejected'])}/{len(m1['other'])})        "
              f"{f(m4['rejected'])} / {f(m4['other'])} ({len(m4['rejected'])}/{len(m4['other'])})")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1)); print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
