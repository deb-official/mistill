#!/usr/bin/env python3
"""DT-015 run C, amendment 3 (PLAN/DT-015-PLACEBO-R6.md §7): the placebo set must differ from the attention-only arm's
effective training set in POSITION ONLY.

The trainer (scripts/train_student.py MechArm, through scripts/dt015/train_placebo.py for the placebo) pairs each
student row with a stored teacher row by the row key (kind, code, mention_index, anchor, w); `mistill.targets.align`
keeps the LAST teacher row of a repeated key. The effective set of an arm on a note is therefore the multiset of
(student row, teacher row) pairs align returns. This script rebuilds both arms' student side on CPU exactly as the
trainer does (the same functions: MechArm.events_of / student_ids, PlaceboMechArm.student_ids, targets.build_plan,
row_keys, align, event_keys) with the student's tokenizer, and asserts per note, per phase, per seed:

  * the same number of aligned row pairs per (teacher pool, student pool), and of aligned event pairs (the m rows);
  * the same MULTISET of pair identities, where a pair's identity is the teacher row's key with the placebo anchor
    mapped back to its source (decision) anchor, the teacher pool, the student pool, the student row's w, and the
    identity of the teacher EVENT whose row is used (char_index, target id, the per-event bucket spans) -- so the same
    teacher row is chosen by the last-row rule on both sides, and each pair's target is the same event's row moved to
    its placebo position (recomputed there by the teacher; the content is the teacher's attention AT that position).

Notes are read only for their token offsets; nothing printed carries note text, tokens or ids (counts only).

  python scripts/dt015/match_check.py --ranked $A/DT-001/targets_mech_dtk --placebo $A/DT-015/targets_mech_dtk_placebo \\
      --data $D/data/mimic4/dtk --traces $A/TR-008 --student $D/models/SmolLM3-3B --seeds 0,1,2 --out $A/DT-015/placebo_match.json
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from mistill import targets as TG  # noqa: E402


def ev_ident(e):
    sp = json.dumps({k: [list(x) for x in v] for k, v in sorted(e["spans"].items())}, sort_keys=True)
    return (e["char_index"], e["target_id"], hashlib.sha1(sp.encode()).hexdigest()[:12])


def pair_identities(keys_t, rows_t, events_t, keys_s, pools_s, ws_s, src_of=None):
    """Counter of pair identities for one phase: align(keys_t, keys_s) as the trainer does; src_of maps a placebo
    row key prefix (kind, code, mention_index, anchor) to its source anchor (None: the ranked set, anchors kept)."""
    keys_t = [tuple(k) for k in keys_t]
    it, is_ = TG.align(keys_t, [tuple(k) for k in keys_s])
    out = Counter()
    for t, j in zip(it, is_):
        k = keys_t[t]
        a = k[3] if src_of is None else src_of[k[:4]]
        r = rows_t[t]
        out[(k[0], k[1], k[2], a, k[4], r[1], pools_s[j], ws_s[j], ev_ident(events_t[r[2]]))] += 1
    return out


def event_pairs(keys_t, rows_t, keys_s, rows_s):
    et, es = TG.align(TG.event_keys([tuple(k) for k in keys_t], [TG.Row(*r) for r in rows_t]),
                      TG.event_keys([tuple(k) for k in keys_s], rows_s))
    return len(et)


def compare(att, pla):
    """(equal, stats) of two pair-identity Counters."""
    def by_pool(c):
        d = Counter()
        for k, v in c.items():
            d[(k[5], k[6])] += v
        return d
    return att == pla, {"pairs_att": sum(att.values()), "pairs_pla": sum(pla.values()),
                        "by_pool_att": {f"{a}/{b}": n for (a, b), n in by_pool(att).items()},
                        "by_pool_pla": {f"{a}/{b}": n for (a, b), n in by_pool(pla).items()},
                        "only_att": sum((att - pla).values()), "only_pla": sum((pla - att).values())}


def merge(parts):
    """One result from shard results (--shard i/n runs over disjoint notes)."""
    res = {"notes": 0, "notes_train": 0, "missing_placebo": 0, "bad": {}, "bad_train": {}, "pairs_att": {}, "pairs_pla": {},
           "event_pairs_equal": True, "reused_events": 0, "placebo_events": 0, "shards": len(parts)}
    for r in parts:
        for k in ("notes", "notes_train", "missing_placebo", "reused_events", "placebo_events"):
            res[k] += r[k]
        for k in ("bad", "bad_train", "pairs_att", "pairs_pla"):
            for kk, v in r[k].items():
                res[k][kk] = res[k].get(kk, 0) + v
        res["event_pairs_equal"] &= r["event_pairs_equal"]
    return finish(res)


def finish(res):
    res["reused_share"] = res["reused_events"] / max(res["placebo_events"], 1)
    res["verdict"] = "PASS" if (res["missing_placebo"] == 0 and all(v == 0 for v in res["bad"].values())
                                and res["pairs_att"] == res["pairs_pla"] and res["event_pairs_equal"]) else "FAIL"
    return res


class _Arm:
    """The attributes MechArm.student_ids / PlaceboMechArm.student_ids read."""


def main(argv=None):
    import torch
    from transformers import AutoTokenizer
    import train_student as TS
    import train_placebo as TPL
    import placebo as PL
    from mistill.tasks import get_task
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", default=""); ap.add_argument("--placebo", default="")
    ap.add_argument("--data", default=""); ap.add_argument("--traces", default=""); ap.add_argument("--student", default="")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--shard", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", default="", help="comma-separated shard outputs: write their merged result to --out and stop")
    a = ap.parse_args(argv)
    if a.merge:
        res = merge([json.loads(Path(f).read_text()) for f in a.merge.split(",")])
        Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
        return 0 if res["verdict"] == "PASS" else 1
    cfg = json.loads((Path(a.ranked) / "mech_config.json").read_text())
    task = get_task(cfg.get("task", "icd"))
    tok = AutoTokenizer.from_pretrained(a.student)
    inv = task.load_inventory(a.data, tok, mode="token")
    manifest = PL.load_manifest(a.data)
    seeds = [int(x) for x in a.seeds.split(",")]
    files = PL.ranked_files(a.ranked, a.shard, a.limit)
    res = {"notes": 0, "notes_train": 0, "missing_placebo": 0, "bad": {str(s): 0 for s in seeds},
           "bad_train": {str(s): 0 for s in seeds}, "pairs_att": {}, "pairs_pla": {}, "event_pairs_equal": True,
           "reused_events": 0, "placebo_events": 0}
    t0 = time.time()
    for n_done, f in enumerate(files, 1):
        name = os.path.basename(f); ex = name[: -len(".mech.pt")]
        pf = Path(a.placebo) / name
        if not pf.exists():
            res["missing_placebo"] += 1; continue
        rk = torch.load(f, weights_only=False, map_location="cpu"); pl = torch.load(pf, weights_only=False, map_location="cpu")
        m, prompt, trace = PL.note_text(ex, a.data, a.traces, manifest)
        train = m.get("split") == "train"
        res["notes"] += 1; res["notes_train"] += int(train)
        res["reused_events"] += pl.get(PL.PLACEBO_KEY, {}).get("reused", 0); res["placebo_events"] += pl.get(PL.PLACEBO_KEY, {}).get("placed", 0)
        ids, n_prompt, off, text = TS.encode_sequence(tok, prompt, trace, cfg.get("thinking", True))
        coff = TG.canonical_offsets(off, n_prompt, text, prompt)
        src_of = {(e["kind"], e["code"], e["mention_index"], e["anchor"]): e["source_anchor"] for e in pl["events"]}
        for s in seeds:
            arm = _Arm(); arm.task, arm.seed, arm.example_id = task, s, ex
            arm.prompt_len, arm.full, arm.buckets = len(prompt), prompt + trace, task.build_buckets(prompt, trace)
            ev_r = TS.MechArm.student_ids(arm, TS.MechArm.events_of(arm, rk), trace, tok, inv)
            arm._src = [e["source_anchor"] for e in pl["events"]]
            ev_p = TPL.PlaceboMechArm.student_ids(arm, TS.MechArm.events_of(arm, pl), trace, tok, inv)
            ok = True
            for phase in task.spec.loss_phases:
                plans = [TG.build_plan(ev, coff, text=arm.full, window=cfg["window"], lo=n_prompt, phases=task.spec.loss_phases,
                                       phase_of=task.spec.phase_of, pool_of=task.spec.pool_of) for ev in (ev_r, ev_p)]
                cs = []
                for rec, plan, so in ((rk, plans[0], None), (pl, plans[1], src_of)):
                    st = rec["phases"].get(phase)
                    if st is None or not plan.rows.get(phase):
                        cs.append((Counter(), 0)); continue
                    rows_s = plan.rows[phase]
                    cs.append((pair_identities(st["keys"], st["rows"], rec["events"], TG.row_keys(plan, phase),
                                               [r.pool for r in rows_s], [r.w for r in rows_s], so),
                               event_pairs(st["keys"], st["rows"], TG.row_keys(plan, phase), rows_s)))
                eq, stt = compare(cs[0][0], cs[1][0])
                if cs[0][1] != cs[1][1]:
                    eq = False; res["event_pairs_equal"] = False
                ok &= eq
                if s == seeds[0]:
                    for side, d in (("pairs_att", stt["by_pool_att"]), ("pairs_pla", stt["by_pool_pla"])):
                        for kk, v in d.items():
                            res[side][f"{phase}/{kk}"] = res[side].get(f"{phase}/{kk}", 0) + v
            if not ok:
                res["bad"][str(s)] += 1; res["bad_train"][str(s)] += int(train)
        if n_done % 25 == 0 or n_done == len(files):
            print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(files)} ({time.time() - t0:.0f}s); bad {res['bad']}", flush=True)
    res = finish(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
