"""DT-005 reassessment (g), record §4.9 / amendment A1: the event-audit sheet for a SITE's P2C population in the two-question form your
review proposed -- (1) extraction correctness (gate) and (2) semantic status (reported). A seeded sample of the P2C events at --site
(at most --per-input per input, --n in total) with what an adjudicator needs: the document head (or task text), the final answer,
X (the item at the event) and Y (the earlier-named alternative), their relation, whether each is gold (EURLEX: in the gold set;
programming: called in the canonical solution) and in the final answer, the passage around the event and the passages that name Y
before it. Blank verdict columns; the AI draft goes in a separate <sheet>.ai_draft.csv (house rule U3).
Writes <out>/audit_sheet.csv, <out>/audit_sheet.md and <out>/SAMPLE.json.

  python scripts/dt005/event_audit_sheet_a1.py --task eurlex_to --site trace --data $D/data/eurlex57k/screen/b1 \
      --run $A/DT-005/eurlex/TR-b1 --model $D/models/Qwen3-14B --out $A/DT-005/eurlex_to/audit_b1_trace --n 40 --per-input 2
"""
import argparse, csv, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.events import encode_with_offsets   # noqa: E402
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402
from mistill.tasks import bigcodebench as bcb    # noqa: E402

SEED = 20261027
WIN = 260
Q1 = ("extraction_correct (y / n / unsure; unsure counts as n): is this a correctly extracted event of the declared kind -- X is the "
      "item named at this point, Y really is named earlier in the reasoning as a candidate, the order is right, both are the "
      "intended concepts / APIs, and the declared structural relation holds (no misattribution, non-callable artefact or "
      "alignment failure)? If n, say which: mention / token / order / identity / relation / misattribution / non-callable / alignment.")
Q2 = ("semantic_status: verified_rejection (the reasoning weighs Y against X for this decision and settles on X) / enumeration "
      "(Y and X listed as options without weighing) / co_valid (both judged applicable) / different_purpose (Y named for another "
      "reason or step) / unclear.")


def window(text, a, b):
    a0, b0 = max(0, a - WIN), min(len(text), b + WIN)
    return ("…" if a0 else "") + text[a0:b0].replace("\n", " ⏎ ") + ("…" if b0 < len(text) else "")


def earlier(text, needle, before, k=3):
    out = []
    for m in re.finditer(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text[:before], re.I):
        out.append(window(text, m.start(), m.end()))
    return out[-k:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--site", default="trace")
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--per-input", type=int, default=2)
    args = ap.parse_args()
    task = get_task(args.task)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    data, run, out = Path(args.data), Path(args.run), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    inv = task.load_inventory(data, tok)
    code_task = not hasattr(task, "cfg")
    canon_calls = {}                                          # programming: module-qualified calls of each canonical solution
    if code_task:
        cov = json.loads((data.parents[1] / "call_coverage_canonical.json").read_text())["per_task"]
        canon_calls = {t: set(v.get("qualified", {})) | set(v.get("from_imports", {}).values()) for t, v in cov.items()}
    rng = random.Random(SEED)
    per_input, n_events = [], 0
    for m in man:
        ex = m["example_id"]; d = run / "examples" / ex
        if not (d / "trace.txt").exists():
            continue
        trace = (d / "trace.txt").read_text()
        ctx = task.example_context(inv, ex)
        ev, _ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
        p2c = [e for e in ev if e.kind == "P2C" and (getattr(e, "site", "") or "") == args.site]
        n_events += len(p2c)
        if p2c:
            per_input.append((ex, m, trace, ctx, rng.sample(p2c, min(args.per_input, len(p2c))), len(p2c)))
    flat = [(ex, m, trace, ctx, e, n) for ex, m, trace, ctx, pick, n in per_input for e in pick]
    rng.shuffle(flat)
    flat = flat[: args.n]
    rows = []
    for i, (ex, m, trace, ctx, e, n) in enumerate(flat, 1):
        _, toffs = encode_with_offsets(tok, trace)
        pos = toffs[e.q][1] - e.char_index                     # the item's first character at the event (trace coordinates)
        cut = trace.rindex("</think>") if "</think>" in trace else len(trace)
        prompt = (data / ex / "prompt.txt").read_text()
        if code_task:
            doc = prompt[:600].replace("\n", " ⏎ ")
            code = task.parse_answer(trace)[0] or ""
            ny, nx = e.sibling.split(".")[-1], e.code.split(".")[-1]
            used = lambda a: bool(re.search(r"\.%s\b|\bimport\b[^\n]*\b%s\b" % (re.escape(a), re.escape(a)), code))
            x_in, y_in = used(nx), used(ny)
            final = " ⏎ ".join(l.strip() for l in code.splitlines() if re.search(r"\b(%s|%s)\b" % (re.escape(nx), re.escape(ny)), l))[:600]
            rel = "same module, different attribute"
            cc = canon_calls.get(m.get("source_id", ""), set())
            x_g, y_g = e.code in cc, e.sibling in cc                  # "gold" for code = called in the canonical solution
        else:
            doc = prompt[prompt.index("\n" + task.cfg.doc_header) + 1 + len(task.cfg.doc_header):][:600].replace("\n", " ⏎ ")
            items = task.parse_answer(trace)[0]
            final = " | ".join(items)
            ny, nx = e.sibling, e.code
            fin = {x.casefold() for x in items}
            x_in, y_in = nx.casefold() in fin, ny.casefold() in fin
            cx = next((c for c in ctx if c["surface"] == e.code), None); cy = next((c for c in ctx if c["surface"] == e.sibling), None)
            rel = task.relation(cx, cy) if cx and cy else "?"
            gold = m.get("gold")
            if args.task == "codiesp":                        # DT-006 step 2: gold = the document's CIE-10-ES codes (list or {"codes"})
                from mistill.tasks.codiesp import gold_codes
                gold_titles = {g.casefold() for g in gold_codes(gold)}
            else:
                gold_titles = {g.casefold() for g in (gold.get("titles", []) if isinstance(gold, dict) else [])}
            x_g, y_g = e.code.casefold() in gold_titles, e.sibling.casefold() in gold_titles
        rows.append({"row": i, "example_id": ex, "site": args.site, "X_at_event": e.code, "Y_named_earlier": e.sibling, "relation": rel,
                     "X_gold": x_g, "Y_gold": y_g, "X_in_final": x_in, "Y_in_final": y_in,
                     "p2c_events_in_input": n, "event_passage": window(trace, pos, pos + len(e.code)) if pos < cut else "(after </think>)",
                     "Y_earlier_in_reasoning": "  ‖  ".join(earlier(trace[:cut], ny, pos)), "final_answer": final, "task_text": doc,
                     "extraction_correct": "", "extraction_failure": "", "semantic_status": "", "note": ""})
    cols = list(rows[0].keys()) if rows else ["row"]
    with open(out / "audit_sheet.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    md = [f"# Event audit sheet (amendment A1 form) — {args.task}, site {args.site}, {run.name}: {len(rows)} sampled P2C events from "
          f"{len(per_input)} inputs ({n_events} events in the population); seed {SEED}, ≤ {args.per_input} per input\n",
          f"**Question 1 (the gate).** {Q1}\n", f"**Question 2 (reported).** {Q2}\n"]
    for r in rows:
        md.append(f"## {r['row']}. {r['example_id']} — X = `{r['X_at_event']}` · Y = `{r['Y_named_earlier']}` ({r['relation']}; X gold {r['X_gold']}, "
                  f"Y gold {r['Y_gold']}; in the final answer X {r['X_in_final']}, Y {r['Y_in_final']})\n")
        md.append(f"- task: {r['task_text']}\n- at the event (X): {r['event_passage']}\n- Y earlier: {r['Y_earlier_in_reasoning']}\n"
                  f"- final answer: {r['final_answer']}\n- **extraction_correct:** ___ (failure: ___)  **semantic_status:** ___  **note:** ___\n")
    (out / "audit_sheet.md").write_text("\n".join(md))
    (out / "SAMPLE.json").write_text(json.dumps({"seed": SEED, "site": args.site, "n": len(rows), "per_input": args.per_input,
                                                  "inputs_with_p2c": len(per_input), "events_in_population": n_events,
                                                  "rows": [{"row": r["row"], "example_id": r["example_id"], "X": r["X_at_event"], "Y": r["Y_named_earlier"]} for r in rows]}, indent=1))
    print(f"audit sheet (A1): {len(rows)} rows from {len(per_input)} inputs ({n_events} {args.site} P2C events) -> {out}")


if __name__ == "__main__":
    main()
