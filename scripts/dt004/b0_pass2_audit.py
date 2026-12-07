#!/usr/bin/env python3
"""DT-004 B0 item 1 / 4a: audit of the A1 pass-2 HF directories as stored -- (i) slot completeness per arm (cases with
all N samples in both conditions), (ii) the random-draw provenance: the protocol-1 seeds every set actually received,
whether protocol 1 reproduces the stored draws exactly, and which drawn heads coincided across sets and runs, (iii) what
protocol 2 would have drawn instead (for the record; nothing is regenerated). Reads selection.json / config.json / file
names only; no generation text.

  python scripts/dt004/b0_pass2_audit.py --root $A/REBUTTAL/A1/pilot_dev30_au2/hf --arms teacher:40,Qwen3-4B__mech__s0:32,Qwen3-4B__vanilla_bf16__s0:32 --out ... --md ...
"""
import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rebuttal"))
from ef_draws import LEGACY, CURRENT, build_draws, draw_seed      # noqa: E402


def parse_head(s):
    m = re.fullmatch(r"L(\d+)H(\d+)", s); return (int(m.group(1)), int(m.group(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--arms", required=True, help="name:n_heads,...")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    args = ap.parse_args()
    root = Path(args.root)
    res = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "root": str(root), "arms": {}}
    md = [f"# A1 pass-2 HF directories as stored — slot completeness and draw provenance ({res['written_at']})", "", f"root `{root}`", ""]
    all_draws = {}                                                   # (arm, set, kind) -> set of heads
    for spec in args.arms.split(","):
        arm, nh = spec.split(":"); nh = int(nh)
        d = root / arm
        cfg = json.loads((d / "config.json").read_text()); sel = json.loads((d / "selection.json").read_text())
        n = cfg["n_samples"]; conds = cfg["conds"]
        A = {"n_heads": nh, "regime": cfg["regime"], "n_samples": n, "conds": conds, "random_draws": cfg["random_draws"], "draw_protocol_recorded": cfg.get("draw_protocol"),
             "keymask_fast": cfg.get("keymask_fast"), "prompt_cache": cfg.get("prompt_cache"), "written_at": cfg.get("written_at"), "arms": {}, "sets": {}}
        cases = sorted(sel["cases"])
        for a in cfg["arms"]:
            per = {}
            for c in conds:
                g = d / a / c / "generations"
                files = {p.name for p in g.glob("*.txt")} if g.exists() else set()
                per[c] = sum(all(f"{cid}__s{k}.txt" in files for k in range(n)) for cid in cases)
            A["arms"][a] = {"complete_cases": per, "complete_both": sum(all(all((d / a / c / "generations" / f"{cid}__s{k}.txt").exists() for k in range(n)) for c in conds) for cid in cases)}
        # draws: recompute under protocol 1 and 2 from the stored heads
        sets = [(name, [parse_head(h) for h in s["heads"]], s.get("source")) for name, s in sel["sets"].items()]
        _, rec1 = build_draws(sets, nh, cfg["random_draws"], LEGACY)
        _, rec2 = build_draws(sets, nh, cfg["random_draws"], CURRENT)
        for name, s in sel["sets"].items():
            A["sets"][name] = {"n": len(s["heads"]), "heads": s["heads"], "seed_p1_randheads_d0": draw_seed(name, "randheads", 0, LEGACY), "seed_p1_randsets_d0": draw_seed(name, "randsets", 0, LEGACY),
                               "stored_randheads": s["randheads"], "stored_randsets": s["randsets"],
                               "protocol1_reproduces_stored": rec1[name]["randheads"] == s["randheads"] and rec1[name]["randsets"] == s["randsets"],
                               "protocol2_randheads": rec2[name]["randheads"], "protocol2_randsets": rec2[name]["randsets"],
                               "p2_vs_stored_overlap": {k: [len(set(x) & set(y)) for x, y in zip(rec2[name][k], s[k])] for k in ("randheads", "randsets")}}
            for k in ("randheads", "randsets"):
                for di, dl in enumerate(s[k]):
                    all_draws[(arm, name, k, di)] = set(dl)
        res["arms"][arm] = A
        md += [f"## {arm} (regime {cfg['regime']}, N {n}, draws {cfg['random_draws']}, keymask_fast {cfg.get('keymask_fast')}, config written {cfg.get('written_at')})", "",
               "| arm dir | complete cases " + " / ".join(conds) + " | complete both |", "|---|---|---|"]
        for a, r in A["arms"].items():
            md.append(f"| {a} | " + " / ".join(str(r["complete_cases"][c]) for c in conds) + f" | {r['complete_both']} / {len(cases)} |")
        md += ["", "| set | heads | protocol-1 seed (randheads d0) | protocol 1 reproduces the stored draws | heads a protocol-2 draw would share with the stored one (randheads / randsets, per draw) |", "|---|---|---|---|---|"]
        for name, S in A["sets"].items():
            md.append(f"| {name} | {S['n']} | {S['seed_p1_randheads_d0']} | {'yes' if S['protocol1_reproduces_stored'] else 'NO'} | {S['p2_vs_stored_overlap']['randheads']} / {S['p2_vs_stored_overlap']['randsets']} |")
        md.append("")
    # coincidences across (arm, set) pairs
    keys = sorted(all_draws)
    coinc = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if a[2] != b[2]:
                continue
            inter = all_draws[a] & all_draws[b]
            if inter:
                coinc.append({"a": list(a), "b": list(b), "shared": sorted(inter)})
    res["coincidences"] = coinc
    seeds = {(arm, name, k): res["arms"][arm]["sets"][name][f"seed_p1_{k}_d0"] for arm in res["arms"] for name in res["arms"][arm]["sets"] for k in ("randheads", "randsets")}
    res["protocol1_seed_identical_across_sets"] = {k: len({v for (a_, n_, k_), v in seeds.items() if k_ == k}) == 1 for k in ("randheads", "randsets")}
    md += ["## Drawn heads shared between any two stored draws of the same kind (across sets and runs)", ""]
    if coinc:
        md += ["| draw a | draw b | shared heads |", "|---|---|---|"] + [f"| {'/'.join(map(str, c['a']))} | {'/'.join(map(str, c['b']))} | {', '.join(c['shared'])} |" for c in coinc]
    else:
        md.append("none")
    md += ["", f"protocol-1 seed identical across every set: randheads {res['protocol1_seed_identical_across_sets']['randheads']}, randsets {res['protocol1_seed_identical_across_sets']['randsets']}"]
    text = "\n".join(md) + "\n"; print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))
    if args.md:
        Path(args.md).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
