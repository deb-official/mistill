#!/usr/bin/env python3
"""DT-004 B0 item 4b (PLAN §5.5 defect 2, E16): rebuild the student head pools of stored training runs from their
config.json (student_head_sets, student_locus_sets, k, tau_scale, heads, pool_seed / seed) with the trainer's own code
(train_student.student_pools -> mistill.mech.resample_pool), compare them across runs, and write the identities + weights
that the runs never serialised. The HF `final/config.json` gives n_layers / n_heads. Host paths in the stored config
(a rented box's own tree) are re-rooted onto --durable by their `artifacts/...` / `data/...` / `models/...` suffix. No model, CPU.

  python scripts/dt004/recompute_pool.py --durable $D --runs DT-001/runs/Qwen3-4B__mech_randheads_pool0_l0.3__s0,... --out $A/REBUTTAL/B0/a2_pools.json --md ...
"""
import argparse, json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from train_student import student_pools, pools_equal      # noqa: E402


def reroot(path, durable):
    if not path:
        return ""
    p = Path(path)
    if p.exists():
        return str(p)
    m = re.search(r"/(artifacts|data|models)/(.*)$", str(path))
    if m:
        q = Path(durable) / m.group(1) / m.group(2)
        if q.exists():
            return str(q)
    raise FileNotFoundError(f"{path} (not found, no re-root under {durable})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--durable", required=True); ap.add_argument("--runs", required=True, help="comma-separated run dirs relative to $durable/artifacts")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    args = ap.parse_args()
    D = Path(args.durable)
    runs = {}
    for rel in [x for x in args.runs.split(",") if x]:
        rd = D / "artifacts" / rel
        cfg = json.loads((rd / "config.json").read_text())
        hf = json.loads((rd / "final" / "config.json").read_text())
        n_layers, n_heads = hf["num_hidden_layers"], hf["num_attention_heads"]
        pool_seed = cfg["pool_seed"] if cfg.get("pool_seed") is not None else cfg["seed"]
        hs = reroot(cfg["student_head_sets"], D); ls = reroot(cfg.get("student_locus_sets") or "", D) if cfg.get("student_locus_sets") else ""
        raw = student_pools(hs, ls, cfg["k"], cfg["tau_scale"], cfg["heads"], pool_seed, n_layers, n_heads, log=lambda m: None)
        runs[rel] = {"heads_mode": cfg["heads"], "seed": cfg["seed"], "pool_seed": cfg.get("pool_seed"), "pool_seed_effective": pool_seed, "k": cfg["k"], "tau_scale": cfg["tau_scale"],
                     "student_head_sets": cfg["student_head_sets"], "student_head_sets_resolved": hs, "student_locus_sets": cfg.get("student_locus_sets") or "",
                     "n_layers": n_layers, "n_heads": n_heads, "lambda": [cfg.get("lambda_p1"), cfg.get("lambda_p2")], "started": cfg.get("started"),
                     "pools": {kind: dict(sorted(w.items(), key=lambda kv: -kv[1])) for kind, w in raw.items()},
                     "stored_pools_in_config": "pools" in cfg}
        print(f"{rel}: heads={cfg['heads']} seed={cfg['seed']} pool_seed={cfg.get('pool_seed')} -> " + ", ".join(f"{k}: {len(w)} heads, top {max(w, key=w.get)} {max(w.values()):.3f}" for k, w in raw.items()))
    names = list(runs)
    cmp = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = runs[names[i]]["pools"], runs[names[j]]["pools"]
            row = {"a": names[i], "b": names[j], "identical": pools_equal(a, b), "overlap": {k: len(set(a[k]) & set(b[k])) for k in a if k in b}}
            cmp.append(row)
            print(f"  {names[i]} vs {names[j]}: identical={row['identical']} overlap " + " ".join(f"{k}={v}/{len(a[k])}" for k, v in row["overlap"].items()))
    res = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "durable": str(D), "runs": runs, "comparisons": cmp,
           "method": "train_student.student_pools (mistill.mech.resample_pool): random.Random(pool_seed*104729 + {P1:1,P2:2,P2C:3,locus:4}).sample(ranking_contrast, len(HD pool)); weights = the HD pool's sorted weight profile"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))
    if args.md:
        L = ["# A2 / W2.2 RandHeads pools recomputed from the stored configs (DT-004 B0 item 4b)", "", f"written {res['written_at']}; method: {res['method']}", "",
             "| run | heads | seed | pool_seed | effective | k | τ | head sets | P1 top-3 | P2 top-3 | P2C top-3 | locus top-3 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in runs.items():
            top = lambda k: ", ".join(list(r["pools"][k])[:3])
            L.append(f"| `{n}` | {r['heads_mode']} | {r['seed']} | {r['pool_seed']} | {r['pool_seed_effective']} | {r['k']} | {r['tau_scale']} | `{Path(r['student_head_sets']).parent.name}` | {top('P1')} | {top('P2')} | {top('P2C')} | {top('locus')} |")
        L += ["", "| a | b | identical pools (ids + weights) | overlap P1 / P2 / P2C / locus |", "|---|---|---|---|"]
        for c in cmp:
            L.append(f"| `{c['a']}` | `{c['b']}` | {'yes' if c['identical'] else 'no'} | " + " / ".join(f"{c['overlap'].get(k, '—')}" for k in ("P1", "P2", "P2C", "locus")) + " |")
        Path(args.md).write_text("\n".join(L) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
