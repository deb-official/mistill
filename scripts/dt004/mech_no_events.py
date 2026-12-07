#!/usr/bin/env python3
"""DT-004 Stage 5 -- list the training examples the final-site mech target pass wrote no file for, after checking that
each one has no final-site event under the frozen adapter (an abstaining trace -- v1.4 gives it no mechanism events -- or
a final line in which the adapter locates no answer event). Writes <mech-dir>/no_events.json, which train_student.load_corpus
reads to keep those examples in the mech arms' corpus on L_CoT only, so every arm trains on the same examples in the same
order. Refuses (exit 1) when a missing example HAS final-site events: that is an unfinished target pass, not a no-event case.
Counts and ids only; no trace text is written.

  python scripts/dt004/mech_no_events.py --data $D/data/musique/mq_train2k --traces $A/TR-011-train2k \
      --mech-dir $A/DT-004/targets_mq_mech --model $D/models/Qwen3-14B
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--traces", required=True)
    ap.add_argument("--mech-dir", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="train"); ap.add_argument("--site", default="final")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from mistill.tasks import musique as M
    data, tr, md = Path(a.data), Path(a.traces), Path(a.mech_dir)
    cfg = json.loads((md / "mech_config.json").read_text())
    assert cfg.get("site") == a.site and cfg.get("task") == "musique", f"mech_config site/task {cfg.get('site')}/{cfg.get('task')}"
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    man = [m for m in man if not a.split or m.get("split", a.split) == a.split]
    missing = [m for m in man if not (md / f"{m['example_id']}.mech.pt").exists()]
    tok = AutoTokenizer.from_pretrained(a.model)
    inv = M.TASK.load_inventory(data, tok, "char")
    reasons, bad = {}, []
    for m in missing:
        ex = m["example_id"]
        trace = (tr / "examples" / ex / "trace.txt").read_text()
        events, s = M.extract_events(trace, tok, M.TASK.example_context(inv, ex), m.get("gold", []), example_id=ex)
        if any((getattr(e, "site", "") or "") == a.site for e in events):
            bad.append(ex); continue
        reasons[ex] = "abstention" if s["abstained"] else ("no_final_line" if not s["final_line_found"] else "no_final_event")
    if bad:
        print(f"REFUSED: {len(bad)} examples without a mech file have {a.site}-site events (unfinished target pass?): {bad[:10]}")
        return 1
    out = {"ids": sorted(reasons), "reason": reasons, "counts": dict(collections.Counter(reasons.values())),
           "n_split": len(man), "n_with_targets": len(man) - len(missing), "site": a.site, "adapter": M.ADAPTER_VERSION,
           "head_sets_sha16": cfg.get("head_sets_sha16", "")}
    (md / "no_events.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"no_events.json: {len(reasons)} of {len(man)} ({out['counts']}); {out['n_with_targets']} with targets; adapter {out['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
