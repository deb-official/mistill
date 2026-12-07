"""DT-005 screen, Stage B: the event-audit sheet -- a seeded sample of the proposed P2C events (at most --per-input per input,
--n in total; the screen's criterion: >= 36 / 40 valid, unsure = invalid) with what an adjudicator needs to judge each: the
document head, the final list, the emitted candidate X and the rejected alternative Y, the pair's relation fields, every
reasoning passage that names Y and the passage(s) where X is decided. Blank verdict columns: valid (y / n / unsure) and a reason.
The AI's draft goes in a separate file (<sheet>.ai_draft.csv); the author's adjudication is the record (house rule U3).
Writes <out>/audit_sheet.csv, <out>/audit_sheet.md and <out>/SAMPLE.json (the sampling record).

  python scripts/dt005/event_audit_sheet.py --task eurlex --data $D/data/eurlex57k/screen/b0 --run $A/DT-005/eurlex/TR-b0 \
      --model $D/models/Qwen3-14B --out $A/DT-005/eurlex/audit_b0 --n 40 --per-input 2
"""
import argparse, csv, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402

SEED = 20261027
WIN = 260


def excerpts(text, needle, k=3):
    out = []
    for m in re.finditer(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text, re.I):
        a, b = max(0, m.start() - WIN), min(len(text), m.end() + WIN)
        out.append(("…" if a else "") + text[a:b].replace("\n", " ⏎ ") + ("…" if b < len(text) else ""))
        if len(out) == k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--per-input", type=int, default=2)
    args = ap.parse_args()
    task = get_task(args.task)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    data, run, out = Path(args.data), Path(args.run), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    inv = task.load_inventory(data, tok)
    rng = random.Random(SEED)
    per_input = []
    for m in man:
        ex = m["example_id"]; d = run / "examples" / ex
        if not (d / "trace.txt").exists():
            continue
        trace = (d / "trace.txt").read_text()
        ev, s = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
        pairs = [p for p in s.get("p2c_pairs", [])]
        if pairs:
            pick = rng.sample(pairs, min(args.per_input, len(pairs)))
            per_input.append((ex, m, trace, pick, len(pairs)))
    flat = [(ex, m, trace, p, npairs) for ex, m, trace, pick, npairs in per_input for p in pick]
    rng.shuffle(flat)
    flat = flat[: args.n]
    rows = []
    for i, (ex, m, trace, p, npairs) in enumerate(flat, 1):
        cut = trace.rindex("</think>") if "</think>" in trace else len(trace)
        reasoning = trace[:cut]
        prompt = (data / ex / "prompt.txt").read_text()
        code_task = not hasattr(task, "cfg")                        # bigcodebench: no document header; the final answer is code
        if code_task:
            doc = prompt[:500].replace("\n", " ⏎ ")
            code = task.parse_answer(trace)[0]
            final = [l.strip() for l in code.splitlines() if "." + p["code"].split(".")[-1] in l][:3]
        else:
            doc = prompt[prompt.index("\n" + task.cfg.doc_header) + 1 + len(task.cfg.doc_header):][:500].replace("\n", " ⏎ ")
            final = task.parse_answer(trace)[0]
        ny = p["sibling"].split(".")[-1] if code_task else p["sibling"]
        nx = p["code"].split(".")[-1] if code_task else p["code"]
        rows.append({"row": i, "example_id": ex, "source_id": m.get("source_id", ""), "X_emitted": p["code"], "Y_rejected": p["sibling"],
                     "relation": p.get("rel", ""), "comention": p.get("comention", ""), "X_gold": p.get("code_gold"), "Y_gold": p.get("sibling_gold"),
                     "pairs_in_input": npairs, "final_list": " | ".join(final), "document_head": doc,
                     "Y_named_in_reasoning": "  ‖  ".join(excerpts(reasoning, ny)), "X_in_reasoning": "  ‖  ".join(excerpts(reasoning, nx, 2)),
                     "valid": "", "reason": ""})
    cols = list(rows[0].keys()) if rows else ["row"]
    with open(out / "audit_sheet.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    md = [f"# Event audit sheet — {args.task}, {run.name} ({len(rows)} sampled P2C events from {len(per_input)} inputs with P2C; seed {SEED}, ≤ {args.per_input} per input)\n",
          "Question for each row: does the reasoning treat **Y** as an alternative that is being *rejected for the decision where X is chosen* "
          "(not merely mentioned, not a co-valid label simply left out for its own reasons)? valid = y / n / unsure (unsure counts as invalid).\n"]
    for r in rows:
        md.append(f"## {r['row']}. {r['example_id']} — X = `{r['X_emitted']}` vs Y = `{r['Y_rejected']}` (rel {r['relation']}, co-mention {r['comention']}; X gold {r['X_gold']}, Y gold {r['Y_gold']})\n")
        md.append(f"- document: {r['document_head']}\n- final list: {r['final_list']}\n- Y in the reasoning: {r['Y_named_in_reasoning']}\n- X in the reasoning: {r['X_in_reasoning']}\n- **valid:** ___  **reason:** ___\n")
    (out / "audit_sheet.md").write_text("\n".join(md))
    (out / "SAMPLE.json").write_text(json.dumps({"seed": SEED, "n": len(rows), "per_input": args.per_input, "inputs_with_p2c": len(per_input),
                                                  "rows": [{"row": r["row"], "example_id": r["example_id"], "X": r["X_emitted"], "Y": r["Y_rejected"]} for r in rows]}, indent=1))
    print(f"audit sheet: {len(rows)} rows from {len(per_input)} inputs -> {out}")


if __name__ == "__main__":
    main()
