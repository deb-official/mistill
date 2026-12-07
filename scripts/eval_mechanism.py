"""M1 -- decision-margin agreement (DT-000 §0.3): does the student make the teacher's
decisions at the teacher's decision points?

For every held-out note, the teacher's trace is teacher-forced through the model and, at each
P1 / P2 / P2C event of that trace (re-derived under the model's own tokenizer -- character
mode for Qwen, token mode for a digit-merging tokenizer), the model's margin
`logit(target) - logsumexp(competitors)` is read at the position whose output is the decision.
Reported per kind: the share of events with a positive margin (the model would make the
teacher's decision) and the median margin, per note and pooled, with the NULL events as the
calibration floor exactly as in HD-001. Run once for the teacher itself to get the reference.

M2-M4 (region lift of the model's own ranked heads, near-miss loop-back, causal recovery) are
the HD pipeline pointed at the checkpoint (attribute_heads.py -> read_attribution.py,
read_side.py -> read_readout.py, knockin_bins.py -> read_knockin.py), not this script.
Resumable per note; one forward per note (~ 5 s at 36k tokens).
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attribute_heads import build_sequence, load_model, log  # noqa: E402
from mistill.tasks import TASK_NAMES, get_task  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True, help="teacher run dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path")
    args = ap.parse_args()
    task = get_task(args.task); KINDS = task.spec.all_kinds
    if task.spec.name != "icd":                                   # DT-004: the final answer line is the primary site; report M1 per site too
        KINDS = tuple(KINDS) + tuple(f"{k}@{site}" for k in task.spec.event_kinds for site in ("final", "trace"))
    data, traces, out = Path(args.data), Path(args.traces), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    items = [m for m in manifest if m.get("split", args.split) == args.split]
    if args.limit:
        items = items[: args.limit]
    rows_f = out / "margins.jsonl"
    done = {json.loads(l)["example_id"] for l in rows_f.read_text().splitlines()} if rows_f.exists() else set()
    todo = [m for m in items if m["example_id"] not in done and (traces / "examples" / m["example_id"] / "record.json").exists()]
    log(f"{len(items)} {args.split} notes, {len(done)} done, {len(todo)} to do")
    t0 = time.time()
    if todo:
        model, tok = load_model(args.model, args.yarn_factor)
        inv = task.load_inventory(data, tok, mode=args.event_mode)
        for n, m in enumerate(todo, 1):
            if args.stop_after and time.time() - t0 > args.stop_after:
                log("wall budget spent; rerun to resume"); break
            ex = m["example_id"]
            r = json.loads((traces / "examples" / ex / "record.json").read_text())
            if not (r.get("answer_valid") and r.get("think_closed")):
                continue
            prompt = (data / ex / "prompt.txt").read_text()
            trace = (traces / "examples" / ex / "trace.txt").read_text()
            events, summ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
            summ = {k: v for k, v in summ.items() if k != "surfaces"}
            ids, n_prompt = build_sequence(tok, prompt, trace)
            T = ids.shape[1] - n_prompt
            with torch.no_grad():
                logits = model(ids.to(model.device), logits_to_keep=T).logits[0].float()   # rows = absolute positions n_prompt .. n-1
            rec = {"example_id": ex, "n_events": summ, "margins": {k: [] for k in KINDS}, "gold": {k: [] for k in KINDS}}
            for e in events:
                # trace-relative q (the input token whose output is the decision) -> absolute n_prompt + q -> row q
                row = e.q
                if row < 0 or row >= logits.shape[0]:
                    continue
                lg = logits[row]
                comp = torch.tensor(e.competitor_ids, device=lg.device)
                margin = float(lg[e.target_id] - torch.logsumexp(lg[comp], 0))
                rec["margins"][e.kind].append(round(margin, 4))
                rec["gold"][e.kind].append(bool(e.is_gold))
                if getattr(e, "site", "") and f"{e.kind}@{e.site}" in rec["margins"]:
                    rec["margins"][f"{e.kind}@{e.site}"].append(round(margin, 4)); rec["gold"][f"{e.kind}@{e.site}"].append(bool(e.is_gold))
            with open(rows_f, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if n % 10 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    rows = [json.loads(l) for l in rows_f.read_text().splitlines()]
    res = {"model": args.model, "n_notes": len(rows), "event_mode": args.event_mode, "task": task.spec.name}
    for k in KINDS:
        per_note = [np.array(r["margins"].get(k, [])) for r in rows if r["margins"].get(k)]
        pooled = np.concatenate(per_note) if per_note else np.array([])
        res[k] = {"n_events": int(pooled.size),
                  "frac_positive": float((pooled > 0).mean()) if pooled.size else float("nan"),
                  "median_margin": float(np.median(pooled)) if pooled.size else float("nan"),
                  "per_note_frac_positive": [float((x > 0).mean()) for x in per_note],
                  "per_note_median": [float(np.median(x)) for x in per_note]}
        if k != "NULL":
            g = np.concatenate([np.array(r["margins"][k])[np.array(r["gold"][k], bool)] for r in rows if r["margins"].get(k)]) if per_note else np.array([])
            res[k]["frac_positive_gold"] = float((g > 0).mean()) if g.size else float("nan")
    (out / "mechanism.json").write_text(json.dumps(res, indent=1))
    log("  ".join(f"{k}: pos {res[k]['frac_positive']:.3f} med {res[k]['median_margin']:.2f} (n {res[k]['n_events']})" for k in KINDS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
