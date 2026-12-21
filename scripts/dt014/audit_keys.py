#!/usr/bin/env python3
"""DT-014 run A, the audit (PLAN/DT-014-R2-RUNS.md §A.1): how many stored teacher rows each student's MISTILL training
actually used, under the legacy target key and under the near-miss key. CPU only; aggregates only (no text leaves).

For every training note of the corpus a student trains on (train_student.load_corpus, the 493 dtk train notes), this
rebuilds exactly what MechArm.loss_for builds before any model call -- the student's canonical offsets, its events
(MechArm.events_of; for a cross-tokenizer student MechArm.student_ids, its own target / competitor ids), its plan and
row keys -- and aligns them with the stored teacher rows by both keys. Per phase it counts:

  teacher rows stored; legacy-key groups (a key on more than one teacher row) and the rows in them; teacher rows used
  (distinct aligned teacher rows); student rows built and aligned; student rows aligned to a teacher row of a DIFFERENT
  contrast (its near-miss key differs from the student row's own -- the mis-targeted rows); notes affected; repeated keys
  left under the near-miss key (must be 0, or the strict alignment would refuse the note); for a cross-tokenizer student
  the events whose own competitor ids change between the two matchings, and the events either matching drops.
  Beside: within each legacy group, |c_row - c_used| and KL(p_row || p_used) at the stored teacher rows (how different
  the unused targets are from the one that was used).

  python scripts/dt014/audit_keys.py --student <models>/SmolLM3-3B --data <data>/mimic4/dtk --traces <A>/TR-008 \
      --targets <A>/DT-000/targets_dtk --mech-targets <A>/DT-001/targets_mech_dtk --out <dir>/audit_SmolLM3-3B.json
"""
from __future__ import annotations

import argparse, json, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import train_student as TS  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.buckets import token_bucket  # noqa: E402,F401  (the trainer's import set)
from mistill.tasks import get_task  # noqa: E402

MODES = ("legacy", "nearmiss")
_G = {}


def _init(args):
    from transformers import AutoTokenizer
    task = get_task("icd")
    tok = AutoTokenizer.from_pretrained(args.student)
    cfg = json.loads((Path(args.mech_targets) / "mech_config.json").read_text())
    same_tok = cfg.get("tok_fingerprint") == TG.tokenizer_fingerprint(tok)
    mode = args.event_mode if args.event_mode != "auto" else ("char" if same_tok else "token")
    inv = None if same_tok else task.load_inventory(args.data, tok, mode=mode)
    _G.update(task=task, tok=tok, inv=inv, same_tok=same_tok, event_mode=mode, args=args, window=cfg["window"])   # --window -1


def _fake(ex, prompt, trace, buckets, key):
    return SimpleNamespace(task=_G["task"], seed=0, example_id=ex, prompt_len=len(prompt), buckets=buckets,
                           full=prompt + trace, target_key=key)


def _nm(ev):
    return TG.near_miss_id(ev.spans)


def audit_note(item):
    a, task, tok, inv = _G["args"], _G["task"], _G["tok"], _G["inv"]
    ex = item["example_id"]
    f = Path(a.mech_targets) / f"{ex}.mech.pt"
    if not f.exists():
        return {"ex": ex, "skipped": "no target file"}
    rec = torch.load(f, weights_only=False, map_location="cpu")
    prompt = (Path(a.data) / ex / "prompt.txt").read_text()
    trace = (Path(a.traces) / "examples" / ex / "trace.txt").read_text()
    ids, n_prompt, off, text = TS.encode_sequence(tok, prompt, trace, a.thinking)
    buckets = task.build_buckets(prompt, trace)
    assert len(buckets) == rec["n_base"], ex
    coff = TG.canonical_offsets(off, n_prompt, text, prompt)
    out = {"ex": ex, "phases": {}}
    stored_events = TS.MechArm.events_of(_fake(ex, prompt, trace, buckets, "legacy"), rec)
    ev_by_mode, plan_by_mode = {}, {}
    for key in MODES:
        fake = _fake(ex, prompt, trace, buckets, key)
        evs = TS.MechArm.student_ids(fake, stored_events, trace, tok, inv)
        ev_by_mode[key] = evs
        plan_by_mode[key] = TG.build_plan(evs, coff, text=prompt + trace, window=_G["window"], lo=n_prompt, phases=task.spec.loss_phases, phase_of=task.spec.phase_of,
                                          pool_of=task.spec.pool_of)
    # cross-tokenizer: which events changed their own ids between the matchings, which were dropped
    if inv is not None:
        byk = {}
        for key in MODES:
            byk[key] = {(e.kind, e.code, e.mention_index, e.anchor, _nm(e)): (e.target_id, tuple(e.competitor_ids))
                        for e in ev_by_mode[key]}
        both = set(byk["legacy"]) & set(byk["nearmiss"])
        out["xtok"] = {"events_legacy": len(byk["legacy"]), "events_nearmiss": len(byk["nearmiss"]),
                       "competitor_changed": sum(byk["legacy"][k] != byk["nearmiss"][k] for k in both),
                       "dropped_by_nearmiss": len(set(byk["legacy"]) - set(byk["nearmiss"])),
                       "dropped_by_legacy": len(set(byk["nearmiss"]) - set(byk["legacy"]))}
    for ph, st in rec["phases"].items():
        if ph not in task.spec.loss_phases:
            continue
        r = {}
        kt_leg = TG.stored_row_keys(st, rec["events"], "legacy")
        kt_nm = TG.stored_row_keys(st, rec["events"], "nearmiss")
        dup = TG.duplicate_keys(kt_leg)
        rows_t = st["rows"]
        r["teacher_rows"] = len(kt_leg)
        r["legacy_groups"] = len(dup)
        r["legacy_rows_in_groups"] = sum(dup.values())
        r["legacy_group_sizes"] = dict(Counter(dup.values()))
        r["teacher_rows_never_usable_legacy"] = len(kt_leg) - len(set(kt_leg))
        r["nearmiss_teacher_repeats"] = len(TG.duplicate_keys(kt_nm))
        # how different are the rows a legacy group drops from the one it keeps (stored teacher values)
        last = {k: i for i, k in enumerate(kt_leg)}
        ev_rows = [i for i, rw in enumerate(rows_t) if rw[3] == 0]
        ev_index = {i: j for j, i in enumerate(ev_rows)}
        dc, kl = [], []
        p = st["p"].float()
        for i, k in enumerate(kt_leg):
            if k in dup and last[k] != i:
                u = last[k]
                pi, pu = p[i], p[u]
                kl.append(float((pi * (torch.log(pi + 1e-8) - torch.log(pu + 1e-8))).sum()))
                if i in ev_index and u in ev_index:
                    dc.append(abs(float(st["c"][ev_index[i]]) - float(st["c"][ev_index[u]])))
        r["_dc"], r["_kl"] = dc, kl
        for key in MODES:
            plan = plan_by_mode[key]
            if not plan.rows.get(ph):
                r[key] = {"student_rows": 0, "aligned": 0, "teacher_rows_used": 0, "mistargeted": 0}
                continue
            ks = TG.row_keys(plan, ph, key)
            kt = kt_leg if key == "legacy" else kt_nm
            rep_s = len(TG.duplicate_keys(ks)) if key == "nearmiss" else None
            it, is_ = TG.align(kt, ks, strict=False)
            # identity of each aligned pair under the near-miss key: does the student row get its own contrast?
            nm_t = kt_nm
            nm_s = TG.row_keys(plan, ph, "nearmiss")
            mis = sum(nm_t[i] != nm_s[j] for i, j in zip(it, is_))
            r[key] = {"student_rows": len(ks), "aligned": len(it), "teacher_rows_used": len(set(it)), "mistargeted": mis,
                      "student_repeats": rep_s}
        out["phases"][ph] = r
    return out


def summarise(notes, meta):
    S = {"meta": meta, "n_notes": len(notes), "n_skipped": sum(1 for n in notes if "skipped" in n), "phases": {}}
    phs = sorted({ph for n in notes for ph in n.get("phases", {})})
    for ph in phs:
        rs = [n["phases"][ph] for n in notes if ph in n.get("phases", {})]
        g = Counter()
        for r in rs:
            g.update(r["legacy_group_sizes"])
        T = {"teacher_rows": sum(r["teacher_rows"] for r in rs),
             "legacy_groups": sum(r["legacy_groups"] for r in rs),
             "legacy_rows_in_groups": sum(r["legacy_rows_in_groups"] for r in rs),
             "teacher_rows_never_usable_legacy": sum(r["teacher_rows_never_usable_legacy"] for r in rs),
             "legacy_group_size_hist": {str(k): v for k, v in sorted(g.items(), key=lambda x: int(x[0]))},
             "notes_with_a_group": sum(1 for r in rs if r["legacy_groups"]),
             "nearmiss_teacher_repeats": sum(r["nearmiss_teacher_repeats"] for r in rs)}
        dc = np.array([x for r in rs for x in r["_dc"]]); kl = np.array([x for r in rs for x in r["_kl"]])
        T["dropped_vs_used_abs_dc"] = ({"n": int(dc.size), "median": float(np.median(dc)), "mean": float(dc.mean()),
                                         "p90": float(np.percentile(dc, 90))} if dc.size else {"n": 0})
        T["dropped_vs_used_kl"] = ({"n": int(kl.size), "median": float(np.median(kl)), "mean": float(kl.mean()),
                                     "p90": float(np.percentile(kl, 90))} if kl.size else {"n": 0})
        for key in MODES:
            ks = [r[key] for r in rs]
            T[key] = {"student_rows": sum(k["student_rows"] for k in ks), "aligned": sum(k["aligned"] for k in ks),
                      "teacher_rows_used": sum(k["teacher_rows_used"] for k in ks),
                      "mistargeted_student_rows": sum(k["mistargeted"] for k in ks),
                      "notes_with_mistargeted": sum(1 for k in ks if k["mistargeted"])}
            if key == "nearmiss":
                T[key]["student_repeats"] = sum(k["student_repeats"] or 0 for k in ks)
        T["teacher_rows_unused_legacy"] = T["teacher_rows"] - T["legacy"]["teacher_rows_used"]
        T["teacher_rows_unused_nearmiss"] = T["teacher_rows"] - T["nearmiss"]["teacher_rows_used"]
        S["phases"][ph] = T
    x = [n["xtok"] for n in notes if "xtok" in n]
    if x:
        S["cross_tokenizer"] = {k: sum(v[k] for v in x) for k in x[0]}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="student model dir (its tokenizer is all that is loaded)")
    ap.add_argument("--data", required=True); ap.add_argument("--traces", required=True)
    ap.add_argument("--targets", required=True, help="the logit-target dir load_corpus pairs each example with")
    ap.add_argument("--mech-targets", required=True)
    ap.add_argument("--split", default="train"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--event-mode", default="auto"); ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    items = TS.load_corpus(a.data, a.traces, a.targets, a.split, a.limit, mech_targets=a.mech_targets)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a,)) as ex:
        notes = list(ex.map(audit_note, items, chunksize=4))
    _init(a)
    meta = {"student": Path(a.student).name, "same_tokenizer": _G["same_tok"], "event_mode": _G["event_mode"],
            "mech_targets": a.mech_targets, "split": a.split, "n_items": len(items), "thinking": a.thinking,
            "seconds": round(time.time() - t0, 1)}
    S = summarise(notes, meta)
    Path(a.out).write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
