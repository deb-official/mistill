"""DT-005 screen, Stage B: event coverage of a packed teacher run through the task adapter -- per input the P2 / P2C / NULL
counts, the final list's matching and tokenization failures, the naming forms, the P2C pairs with their relation fields; and
the batch table the screen's criteria read: scoreable inputs / all, inputs with >= 1 eligible P2C / all (parse failures and
event-free inputs stay in the denominator), P2C per input, by relation. Writes <out> (JSON) and prints the table.

  python scripts/dt005/screen_events.py --task eurlex --data $D/data/eurlex57k/screen/b0 --run $A/DT-005/eurlex/TR-b0 \
      --model $D/models/Qwen3-14B --out $A/DT-005/eurlex/EVENTS_b0.json
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    task = get_task(args.task)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    data, run = Path(args.data), Path(args.run)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    inv = task.load_inventory(data, tok)
    rows, rel, forms = [], Counter(), Counter()
    for m in man:
        ex = m["example_id"]; d = run / "examples" / ex
        if not (d / "trace.txt").exists():
            rows.append({"example_id": ex, "packed": False, "scoreable": False, "P2": 0, "P2C": 0}); continue
        rec = json.loads((d / "record.json").read_text())
        ev, s = task.extract_events((d / "trace.txt").read_text(), tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
        s = {k: v for k, v in s.items() if k != "surfaces"}
        for p in s.get("p2c_pairs", []):
            rel[p.get("rel", "?")] += 1
        forms.update(s.get("naming_forms", {}))
        rows.append({"example_id": ex, "packed": True, "scoreable": bool(rec["answer_valid"]) and not rec["hit_token_cap"],
                     "f1": rec["score"].get("f1", rec["score"].get("passed")), **s})
    n = len(rows)
    scoreable = sum(r["scoreable"] for r in rows)
    with_p2c = sum(1 for r in rows if r.get("P2C", 0) > 0)
    table = {"task": args.task, "run": str(run), "n_inputs": n, "scoreable": scoreable, "inputs_with_P2C": with_p2c,
             "P2C_total": sum(r.get("P2C", 0) for r in rows), "P2_total": sum(r.get("P2", 0) for r in rows),
             "P2C_per_input_with": round(sum(r.get("P2C", 0) for r in rows) / max(with_p2c, 1), 2),
             "p2c_pairs_by_relation": dict(rel), "naming_forms": dict(forms),
             "bad_tokenization": sum(r.get("n_bad_tokenization", 0) for r in rows), "case_mismatch_items": sum(r.get("n_case_mismatch", 0) for r in rows),
             "unmatched_items": sum(r.get("n_unmatched", 0) for r in rows), "items": sum(r.get("n_items", 0) for r in rows),
             "named_rejected_mean": round(sum(r.get("n_named_rejected", 0) for r in rows) / n, 2),
             "p2c_rule_fail_total": sum(r.get("p2c_rule_fail", 0) for r in rows)}
    Path(args.out).write_text(json.dumps({"table": table, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
