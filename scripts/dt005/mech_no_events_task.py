#!/usr/bin/env python3
"""DT-005 pilot (record §6.5) -- scripts/dt004/mech_no_events.py for any registry task: list the training examples the site-filtered
mech target pass wrote no file for, after checking that each one has no event of that site under the same adapter. Writes
<mech-dir>/no_events.json, which train_student.load_corpus reads to keep those examples in the mech arms' corpus on L_CoT only, so
every arm trains on the same examples in the same order (the author's §7.6: the no-event fraction and its treatment identical across
arms). Refuses (exit 1) when a missing example HAS events of the site: that is an unfinished target pass, not a no-event case.

  python scripts/dt005/mech_no_events_task.py --task bigcodebench_tci_r1 --site trace --data $D/data/bigcodebench/kodcode/train2k \
      --traces $A/DT-005/pilot/TR-train2k --mech-dir $A/DT-005/pilot/targets_mech --model $D/models/Qwen3-14B
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--site", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--traces", required=True)
    ap.add_argument("--mech-dir", required=True); ap.add_argument("--model", required=True); ap.add_argument("--split", default="train")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    task = get_task(a.task)
    data, tr, md = Path(a.data), Path(a.traces), Path(a.mech_dir)
    cfg = json.loads((md / "mech_config.json").read_text())
    assert cfg.get("site") == a.site and cfg.get("task") == a.task, f"mech_config site/task {cfg.get('site')}/{cfg.get('task')}"
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if not a.split or m.get("split", a.split) == a.split]
    usable = []
    for m in man:                                              # the trainer's own filter (train_student.load_corpus)
        rec = tr / "examples" / m["example_id"] / "record.json"
        if rec.exists():
            r = json.loads(rec.read_text())
            if r.get("answer_valid") and r.get("think_closed") and not r.get("degenerate"):
                usable.append(m)
    missing = [m for m in usable if not (md / f"{m['example_id']}.mech.pt").exists()]
    tok = AutoTokenizer.from_pretrained(a.model)
    inv = task.load_inventory(data, tok)
    reasons, bad = {}, []
    for m in missing:
        ex = m["example_id"]
        trace = (tr / "examples" / ex / "trace.txt").read_text()
        events, s = task.extract_events(trace, tok, task.example_context(inv, ex), m.get("gold", []), example_id=ex)
        if any((getattr(e, "site", "") or "") == a.site and e.kind != "NULL" for e in events):
            bad.append(ex); continue
        reasons[ex] = "no_final_code" if not s.get("final_code_found", True) else f"no_{a.site}_event"
    if bad:
        print(f"REFUSED: {len(bad)} examples without a mech file have {a.site}-site events (unfinished target pass?): {bad[:10]}")
        return 1
    out = {"ids": sorted(reasons), "reason": reasons, "counts": dict(collections.Counter(reasons.values())), "n_split": len(man),
           "n_usable": len(usable), "n_with_targets": len(usable) - len(missing), "site": a.site, "task": a.task,
           "head_sets_sha16": cfg.get("head_sets_sha16", "")}
    (md / "no_events.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"no_events.json: {len(reasons)} of {len(usable)} usable ({out['counts']}); {out['n_with_targets']} with targets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
