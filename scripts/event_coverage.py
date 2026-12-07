#!/usr/bin/env python3
"""W0.4 / S2-D: how many of the teacher's supervised events does each student tokenizer realize?

Mirrors MechArm.student_ids in train_student.py: for a cross-tokenizer student, the student's own events are
extracted from the trace with ITS tokenizer (mistill.events.extract_events + mech.teacher_events), and a teacher event
survives only if the student has an event with the same (kind, code, mention_index, anchor) -- i.e. its own next
token begins at the anchor. A same-tokenizer student keeps every stored event. Counts per kind, per note, over the
stored targets (DT-001/targets_mech_dtk/<ex>.mech.pt), plus the window / event rows per phase the targets carry.

  python scripts/event_coverage.py --data data/mimic4/dtk --traces artifacts/TR-008 --targets artifacts/DT-001/targets_mech_dtk \
      --student models/SmolLM3-3B --mode token --out artifacts/REBUTTAL/W0.4/coverage_smol.json
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.buckets import build_buckets  # noqa: E402
from mistill.events import Inventory, extract_events  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--student", required=True, help="tokenizer dir")
    ap.add_argument("--mode", default="token", choices=["token", "char"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.student)
    inv = Inventory([c for c, _ in json.loads((Path(args.data) / "inventory.json").read_text())], tok, mode=args.mode)
    files = sorted(Path(args.targets).glob("*.mech.pt"))
    if args.limit:
        files = files[: args.limit]
    tot = Counter(); kept = Counter(); rows = Counter(); per_note = []
    fp = None
    for f in files:
        ex = f.name[: -len(".mech.pt")]
        rec = torch.load(f, weights_only=False, map_location="cpu")
        if fp is None:
            fp = rec.get("tok_fingerprint") or rec.get("model")
        prompt = (Path(args.data) / ex / "prompt.txt").read_text()
        trace = (Path(args.traces) / "examples" / ex / "trace.txt").read_text()
        full, n_prompt = prompt + trace, len(prompt)
        buckets = build_buckets(prompt, trace)
        events = [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"], char_index=e["char_index"],
                              anchor=e["anchor"], target_id=e["target_id"], competitor_ids=list(e["competitor_ids"]),
                              spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}) for e in rec["events"]]
        ev, _ = extract_events(trace, tok, inv, gold=[], seed=args.seed)
        t_off = [tuple(o) for o in tok(trace, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        own = {(e.kind, e.code, e.mention_index, e.anchor) for e in M.teacher_events(ev, t_off, n_prompt, buckets, full)}
        c_tot, c_kept = Counter(), Counter()
        for e in events:
            c_tot[e.kind] += 1
            if (e.kind, e.code, e.mention_index, e.anchor) in own:
                c_kept[e.kind] += 1
        tot.update(c_tot); kept.update(c_kept)
        for ph, v in rec["phases"].items():
            rows[ph] += len(v["rows"])
        per_note.append({"example_id": ex, "teacher": dict(c_tot), "kept": dict(c_kept)})
    res = {"student": args.student, "mode": args.mode, "n_notes": len(files), "targets_model": fp,
           "teacher_events": dict(tot), "kept_events": dict(kept),
           "kept_frac": {k: (kept[k] / tot[k] if tot[k] else None) for k in tot},
           "target_rows_per_phase": dict(rows),
           "per_note_kept_frac_median": {k: float(np.median([n["kept"].get(k, 0) / n["teacher"][k] for n in per_note if n["teacher"].get(k)])) for k in tot},
           "notes_with_zero_kept": {k: int(sum(1 for n in per_note if n["teacher"].get(k) and not n["kept"].get(k))) for k in tot},
           "per_note": per_note}
    print(f"{Path(args.student).name} ({args.mode} mode), {len(files)} notes; targets built with {fp}")
    print(f"  {'kind':5s} {'teacher':>8s} {'kept':>8s} {'frac':>6s} {'per-note median':>16s} {'notes w/ 0 kept':>16s}")
    for k in ("P1", "P2", "P2C"):
        if tot[k]:
            print(f"  {k:5s} {tot[k]:8d} {kept[k]:8d} {kept[k] / tot[k]:6.3f} {res['per_note_kept_frac_median'][k]:16.3f} {res['notes_with_zero_kept'][k]:16d}")
    print(f"  target rows per phase: {dict(rows)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
