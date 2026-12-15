#!/usr/bin/env python3
"""W3.1 / Stage 4a: the blinded sampling frame for the P2C audit (runs INSIDE the enclave; its output holds trace text
and is stored only on the DUA machine; only aggregate shares are reported. For the paper's audit the labels were assigned
by an AI assistant that read this sheet; see App. C).

Population: every P2C event with an earlier mention of its sibling (N_positions non-empty) in the Qwen-tokenizer
event records of the 150 test notes (M6-<qwen cell>/<note>/events.jsonl; the records are the same for every Qwen cell
of a note). Strata: realized by the SmolLM3 tokenizer too (present in M6-<smol cell>/<note>/events.jsonl with the
same (code, mention_index, char_index)) x the emitted code is gold x the emitted code is in the teacher's final
answer. A stratified random sample (--n, proportional allocation with a floor per stratum) is exported twice:
  audit_key.jsonl   internal: item id -> note, event id, codes, strata (never shown to the labeler)
  audit_sheet.md    blinded, shuffled: per item the trace context around the earlier sibling mention and around the
                    decision, the two codes with their inventory descriptions, and empty label fields:
                    type {rejected alternative, enumeration/list, both endorsed, other}, clinically meaningful
                    contrast {yes, no, unsure}, notes.
Labels go into audit_labels.csv (item_id,type,meaningful,notes); for the paper's audit an AI assistant assigned them under
the written rule and the author did not relabel them (App. C). read_audit.py (4c) joins them with the key.

  python scripts/audit_frame.py --traces artifacts/TR-008 --qwen-cell artifacts/M6-Qwen3-4B__base \
      --smol-cell artifacts/M6-SmolLM3-3B__base --tokenizer models/Qwen3-4B --inventory data/mimic4/dtk/inventory.json \
      --n 180 --out artifacts/REBUTTAL/W3.1/audit
"""
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.events import encode_with_offsets  # noqa: E402


def window(text, a, b, before, after):
    lo, hi = max(0, a - before), min(len(text), b + after)
    return text[lo:a] + "⟦" + text[a:b] + "⟧" + text[b:hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--qwen-cell", required=True)
    ap.add_argument("--smol-cell", default="")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--n", type=int, default=180)
    ap.add_argument("--floor", type=int, default=8, help="minimum items per non-empty stratum")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=300, help="characters of context on each side")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    desc = {c: d for c, d in json.loads(Path(args.inventory).read_text())}
    qcell, scell = Path(args.qwen_cell), (Path(args.smol_cell) if args.smol_cell else None)
    pop = []
    for nd in sorted(p for p in qcell.iterdir() if (p / "events.jsonl").exists()):
        ex = nd.name
        rec = json.loads((Path(args.traces) / "examples" / ex / "record.json").read_text())
        gold, pred = set(rec["gold"]), set(rec.get("pred") or [])
        trace = (Path(args.traces) / "examples" / ex / "trace.txt").read_text()
        ids, off = encode_with_offsets(tok, trace)
        smol_keys = set()
        if scell and (scell / ex / "events.jsonl").exists():
            smol_keys = {(e["code"], e["mention_index"], e["char_index"]) for e in map(json.loads, (scell / ex / "events.jsonl").read_text().splitlines()) if e["kind"] == "P2C"}
        for i, l in enumerate((nd / "events.jsonl").read_text().splitlines()):
            e = json.loads(l)
            if e["kind"] != "P2C" or not e["N_positions"]:
                continue
            q = e["q"]
            if q >= len(off):
                continue
            npos = sorted(p for p in e["N_positions"] if p < q)
            if not npos:
                continue
            # the most recent earlier sibling mention: its last contiguous run of token positions before q
            run = [npos[-1]]
            for p in reversed(npos[:-1]):
                if p == run[0] - 1:
                    run.insert(0, p)
                else:
                    break
            a, b = off[run[0]][0], off[run[-1]][1]
            qa, qb = off[q][0], off[q][1]
            spos = sorted(p for p in e.get("S_positions", []) if p < q)
            pop.append({"note": ex, "event": i, "code": e["code"], "sibling": e["sibling"], "mention_index": e["mention_index"],
                        "char_index": e["char_index"], "prefix": e["prefix"], "q": q,
                        "aligned_smol": (e["code"], e["mention_index"], e["char_index"]) in smol_keys,
                        "code_gold": e["code"] in gold, "sibling_gold": e["sibling"] in gold,
                        "code_in_answer": e["code"] in pred, "sibling_in_answer": e["sibling"] in pred,
                        "has_S": bool(spos),
                        "ctx_sibling": window(trace, a, b, args.ctx, args.ctx),
                        "ctx_decision": window(trace, qa, qb + 1, args.ctx, 80)})
    strata = defaultdict(list)
    for x in pop:
        strata[(x["aligned_smol"], x["code_gold"], x["code_in_answer"])].append(x)
    rng = random.Random(args.seed)
    alloc = {}
    n_left = args.n
    for k, v in strata.items():
        alloc[k] = min(len(v), args.floor); n_left -= alloc[k]
    rest = {k: len(v) - alloc[k] for k, v in strata.items()}
    tot = sum(rest.values())
    for k in strata:
        if tot > 0 and n_left > 0:
            add = min(rest[k], round(n_left * rest[k] / tot))
            alloc[k] += add
    sample = []
    for k, v in strata.items():
        sample += rng.sample(v, min(alloc[k], len(v)))
    rng.shuffle(sample)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "audit_key.jsonl", "w") as f:
        for j, x in enumerate(sample):
            x["item_id"] = f"A{j + 1:03d}"
            f.write(json.dumps({k: v for k, v in x.items() if not k.startswith("ctx_")}) + "\n")
    with open(out / "audit_sheet.md", "w") as f:
        f.write("# P2C audit sheet (blinded; enclave only)\n\nFor each item: the trace context around the EARLIER mention of the sibling code "
                "(marked ⟦…⟧) and around the decision (the character being emitted is marked). Label the earlier mention of the sibling:\n"
                "type = rejected alternative / enumeration-list / both endorsed / other; meaningful = is the contrast between the two codes "
                "clinically meaningful (yes / no / unsure). Enter labels in audit_labels.csv as item_id,type,meaningful,notes.\n\n")
        for x in sample:
            f.write(f"## {x['item_id']}\n\n**Decision:** emitting `{x['code']}` ({desc.get(x['code'], '?')}), diverging from the earlier-mentioned sibling "
                    f"`{x['sibling']}` ({desc.get(x['sibling'], '?')}) at character {x['char_index']} (prefix `{x['prefix']}`).\n\n"
                    f"**Earlier mention of the sibling:**\n\n```\n{x['ctx_sibling']}\n```\n\n**At the decision:**\n\n```\n{x['ctx_decision']}\n```\n\n"
                    f"type: ____  meaningful: ____  notes: ____\n\n---\n\n")
    (out / "audit_labels.csv").write_text("item_id,type,meaningful,notes\n") if not (out / "audit_labels.csv").exists() else None
    summ = {"population": len(pop), "sample": len(sample), "seed": args.seed,
            "strata": {f"aligned={k[0]},code_gold={k[1]},code_in_answer={k[2]}": {"population": len(v), "sampled": sum(1 for x in sample if (x['aligned_smol'], x['code_gold'], x['code_in_answer']) == k)} for k, v in strata.items()},
            "population_shares": {"aligned_smol": sum(x["aligned_smol"] for x in pop) / len(pop), "code_gold": sum(x["code_gold"] for x in pop) / len(pop),
                                  "sibling_gold": sum(x["sibling_gold"] for x in pop) / len(pop), "code_in_answer": sum(x["code_in_answer"] for x in pop) / len(pop),
                                  "sibling_in_answer": sum(x["sibling_in_answer"] for x in pop) / len(pop), "has_S": sum(x["has_S"] for x in pop) / len(pop)},
            "notes": len({x["note"] for x in pop}), "notes_in_sample": len({x["note"] for x in sample})}
    (out / "frame_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
