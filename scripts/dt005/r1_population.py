"""DT-005 (record §6.5): how the declared first-mention revisions change the event population -- eurlex_to vs eurlex_to_r1 and
bigcodebench_tci vs bigcodebench_tci_r1 on the teacher's existing development runs (TR-b0, TR-b1), trace-site events only. Per task and
batch: inputs with >= 1 P2C, P2C and P2 events, and the P2C events kept (same pair, same position), moved (same pair, another
position), dropped and added; the r1 counters (programming: prompt-copy mentions, non-API mentions, kind-unknown mentions). Development
data only; no model runs. Writes <out>.json and <out>.md.

  python scripts/dt005/r1_population.py --artifacts $A --data $D/data --tok $D/models/Qwen3-14B --out $A/R1_POPULATION
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import get_task   # noqa: E402

PAIRS = (("eurlex", "eurlex57k", "eurlex_to", "eurlex_to_r1"), ("bigcodebench", "bigcodebench", "bigcodebench_tci", "bigcodebench_tci_r1"))


def trace_events(task, inv, tok, d, m):
    ev, s = task.extract_events((d / "trace.txt").read_text(), tok, task.example_context(inv, m["example_id"]), m["gold"], seed=0,
                                example_id=m["example_id"])
    return [e for e in ev if e.site == "trace"], s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--data", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--batches", default="b0,b1")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    A, D = Path(args.artifacts), Path(args.data)
    out, md = {}, ["| Task · batch | Inputs | With ≥ 1 P2C (old → r1) | P2C events (old → r1) | P2C kept · moved · dropped · added | P2 events (old → r1) | r1 counters |",
                   "|---|---|---|---|---|---|---|"]
    for tdir, ds, old, new in PAIRS:
        T0, T1 = get_task(old), get_task(new)
        for b in args.batches.split(","):
            data = D / ds / "screen" / b
            man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
            inv0, inv1 = T0.load_inventory(data, tok), T1.load_inventory(data, tok)
            c, r1c, rows = Counter(), Counter(), []
            for m in man:
                d = A / tdir / f"TR-{b}" / "examples" / m["example_id"]
                if not (d / "trace.txt").exists():
                    continue
                e0, _ = trace_events(T0, inv0, tok, d, m)
                e1, s1 = trace_events(T1, inv1, tok, d, m)
                for k in ("r1_prompt_copy_mentions", "r1_nonapi_mentions", "r1_kind_unknown_mentions"):
                    r1c[k] += s1.get(k, 0)
                p0 = {(e.code, e.sibling): e.q for e in e0 if e.kind == "P2C"}
                p1 = {(e.code, e.sibling): e.q for e in e1 if e.kind == "P2C"}
                n0 = sum(1 for e in e0 if e.kind == "P2C"); n1 = sum(1 for e in e1 if e.kind == "P2C")
                kept = sum(1 for k, q in p0.items() if p1.get(k) == q); moved = sum(1 for k, q in p0.items() if k in p1 and p1[k] != q)
                c.update({"inputs": 1, "with0": int(n0 > 0), "with1": int(n1 > 0), "p2c0": n0, "p2c1": n1, "kept": kept, "moved": moved,
                          "dropped": sum(1 for k in p0 if k not in p1), "added": sum(1 for k in p1 if k not in p0),
                          "p20": sum(1 for e in e0 if e.kind == "P2"), "p21": sum(1 for e in e1 if e.kind == "P2"), "changed": int(p0 != p1)})
                rows.append({"example_id": m["example_id"], "P2C_old": n0, "P2C_r1": n1, "pairs_dropped": sorted(map(list, set(p0) - set(p1))),
                             "pairs_added": sorted(map(list, set(p1) - set(p0)))})
            out[f"{tdir}/{b}"] = {"old": old, "r1": new, **dict(c), **dict(r1c), "rows": rows}
            ctr = " · ".join(f"{k.replace('r1_', '').replace('_mentions', '')} {v}" for k, v in r1c.items()) or "—"
            md.append(f"| {tdir} · {b} | {c['inputs']} | {c['with0']} → {c['with1']} | {c['p2c0']} → {c['p2c1']} | {c['kept']} · {c['moved']} · "
                      f"{c['dropped']} · {c['added']} (inputs changed {c['changed']}) | {c['p20']} → {c['p21']} | {ctr} |")
    Path(args.out + ".json").write_text(json.dumps(out, indent=1))
    Path(args.out + ".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
