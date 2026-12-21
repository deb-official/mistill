#!/usr/bin/env python3
"""DT-015 run C (PLAN/DT-015-PLACEBO-R6.md §2): scripts/train_student.py with the decision-token placebo target set.

train_student.py is not edited (its hash is in earlier campaigns' locks; playbook rule 74: extend by a new file). This
wrapper replaces its MechArm by PlaceboMechArm and calls its main() with the same arguments. The only difference from
MechArm is which events a cross-tokenizer student keeps:

  MechArm.student_ids looks each stored event up in the student's OWN extracted events by (kind, code, mention_index,
  anchor) and drops what the student does not realize. A placebo event's anchor is a prose position, so that lookup is
  made with the event's SOURCE anchor (the decision it was moved from) instead, and the kept event keeps its placebo
  anchor. The student therefore supervises exactly the placebo rows of the decisions it realizes -- the same events the
  matched attention-only arm supervises at the decision positions -- and mistill.targets.build_plan then lays the rows
  out at the placebo anchors (the builder checked that the student's tokenisation decides there).

Guards (refuse to start): the target set's mech_config.json carries the placebo flag; --terms is exactly "attn"
(the placebo stores no write signal); --positions events (RandPos would move the rows again). A same-tokenizer student
(Qwen3-4B; inv None) keeps every stored event, as MechArm does.

  python scripts/dt015/train_placebo.py <every train_student.py argument>
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import train_student as TS  # noqa: E402

PLACEBO_KEY = "dt015_placebo"


def student_events(events, src_anchors, own):
    """The placebo events a student keeps: `events` (MechEvents at their placebo anchors), `src_anchors` the source
    anchor of each, `own` {(kind, code, mention_index, anchor): the student's own MechEvent} (None = same tokenizer:
    every event kept with its stored ids). Each kept event takes the student's own target / competitor ids (unused by
    the attention term; kept so the record is the one MechArm would build)."""
    if own is None:
        return list(events)
    out = []
    for e, a in zip(events, src_anchors):
        o = own.get((e.kind, e.code, e.mention_index, a))
        if o is None:
            continue
        out.append(replace(e, target_id=o.target_id, competitor_ids=list(o.competitor_ids)))
    return out


class PlaceboMechArm(TS.MechArm):
    def __init__(self, targets_dir, head_sets, locus_sets, model, args, log=TS.log, task=None):
        super().__init__(targets_dir, head_sets, locus_sets, model, args, log=log, task=task)
        if PLACEBO_KEY not in self.cfg:
            raise SystemExit(f"train_placebo: {targets_dir} is not a DT-015 placebo set (no {PLACEBO_KEY} in mech_config.json)")
        if self.terms != ("attn",):
            raise SystemExit(f"train_placebo: --terms must be exactly 'attn' (got {','.join(self.terms)}): the placebo stores no write signal")
        if self.positions_mode != "events":
            raise SystemExit("train_placebo: --positions must be events")
        self._src = None
        cf = Path(args.out) / "config.json"            # main() writes it before building the arm and re-reads it after
        if cf.exists():
            cj = json.loads(cf.read_text())
            cj.update({"dt015_placebo_wrapper": "scripts/dt015/train_placebo.py", "dt015_placebo_set": self.cfg[PLACEBO_KEY]})
            cf.write_text(json.dumps(cj, indent=1))
        log(f"placebo: DT-015 target set (gap {self.cfg[PLACEBO_KEY].get('gap')}, built from {self.cfg[PLACEBO_KEY].get('built_from')}); "
            f"rows looked up by their source decision, laid out at the placebo positions")

    def events_of(self, rec):
        self._src = [e["source_anchor"] for e in rec["events"]]
        return super().events_of(rec)

    def student_ids(self, events, trace, tok, inv):
        if inv is None:
            return list(events)
        ev, summ = self.task.extract_events(trace, tok, self.task.example_context(inv, self.example_id), gold=[], seed=self.seed,
                                            example_id=self.example_id)
        t_off = [tuple(o) for o in tok(trace, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        own = {(e.kind, e.code, e.mention_index, e.anchor): e
               for e in self.task.teacher_events(ev, t_off, self.prompt_len, self.buckets, self.full, ctx=summ)}
        return student_events(events, self._src, own)


def main():
    TS.MechArm = PlaceboMechArm
    return TS.main()


if __name__ == "__main__":
    raise SystemExit(main())
