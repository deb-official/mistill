"""Patch-free attention pools and cross-tokenizer event-weight alignment."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from . import targets as TG

POOL_RULE = "attention_mass_top40_rank_decay_1_over_j_plus_1"
CANDIDATES = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def mech_event(e):
    from .mech import MechEvent
    return MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"],
                     char_index=e["char_index"], anchor=e["anchor"], target_id=e["target_id"],
                     competitor_ids=list(e["competitor_ids"]),
                     spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}, q=e.get("q", -1))


def extract_events(task, tok, inv, prompt, trace, gold, seed, example_id):
    from .events import encode_with_offsets
    _, offsets = encode_with_offsets(tok, trace)
    buckets = task.build_buckets(prompt, trace)
    ctx = task.example_context(inv, example_id)
    events, summary = task.extract_events(trace, tok, ctx, gold=gold, seed=seed, example_id=example_id)
    return task.teacher_events(events, offsets, len(prompt), buckets, prompt + trace, ctx=summary)


def matched_pairs(teacher_events, own_events, text, mode="nearmiss"):
    own = {}
    for event in own_events:
        key = (event.kind, event.code, event.mention_index, event.anchor)
        own.setdefault(key, []).append(event)
    pairs = []
    for event in teacher_events:
        key = (event.kind, event.code, event.mention_index, event.anchor)
        other = TG.match_own_event(event, own.get(key, []), mode, text)
        if other is not None:
            pairs.append((event, replace(event, target_id=other.target_id, competitor_ids=list(other.competitor_ids))))
    return pairs


def shared_plans(teacher_events, own_events, teacher_offsets, student_offsets, n_prompt_t, n_prompt_s,
                 text, window, spec):
    pairs = matched_pairs(teacher_events, own_events, text)
    kept = []
    for teacher, student in pairs:
        q = TG.locate(student_offsets, teacher.anchor, n_prompt_s)
        if q is not None and q >= n_prompt_s and TG.decides_at(student_offsets, q, teacher.anchor, text):
            kept.append((teacher, student))
    kwargs = dict(text=text, window=window, phases=spec.loss_phases, phase_of=spec.phase_of, pool_of=spec.pool_of)
    teacher_plan = TG.build_plan([t for t, _ in kept], teacher_offsets, lo=n_prompt_t, **kwargs) if teacher_offsets else None
    student_plan = TG.build_plan([s for _, s in kept], student_offsets, lo=n_prompt_s, **kwargs)
    return teacher_plan, student_plan, len(pairs)


def aligned_event_weights(teacher_record, own_events, student_offsets, n_prompt, n_trace, text, window, spec,
                          multiplier):
    if multiplier <= 0:
        raise ValueError("the event-weight multiplier must be positive")
    teacher_events = [mech_event(e) for e in teacher_record["events"]]
    _, plan, n_matched = shared_plans(teacher_events, own_events, [], student_offsets, 0, n_prompt,
                                      text, window, spec)
    weights = torch.ones(n_trace, dtype=torch.float32)
    teacher_keys = set()
    for phase, record in teacher_record["phases"].items():
        teacher_keys.update(TG.stored_row_keys(record, teacher_record["events"], "nearmiss"))
    student_keys = set()
    for phase in spec.loss_phases:
        keys = TG.row_keys(plan, phase, "nearmiss")
        if TG.duplicate_keys(keys):
            raise ValueError("repeated student keys under nearmiss alignment")
        for row, key in zip(plan.rows[phase], keys):
            student_keys.add(key)
            if key in teacher_keys:
                weights[row.pos - n_prompt] = multiplier
    if set(teacher_keys) & set(student_keys) and not torch.any(weights > 1):
        raise ValueError("aligned events produced no weighted positions")
    counts = {"teacher_events": len(teacher_events), "student_events": len(own_events),
              "matched_events": n_matched, "located_events": len(plan.events),
              "teacher_rows": len(teacher_keys), "student_rows": len(student_keys),
              "shared_rows": len(teacher_keys & student_keys),
              "weighted_positions": int(torch.count_nonzero(weights > 1))}
    return weights, counts


def rank_decay_pools(ranking, k=40):
    if k <= 0:
        raise ValueError("pool size must be positive")
    weights = [1.0 / (j + 1) for j in range(k)]
    total = sum(weights)
    pools = {}
    for kind in ("P1", "P2", "P2C"):
        heads = list(ranking[kind][:k])
        if len(heads) != k or len(set(heads)) != k:
            raise ValueError(f"{kind}: need {k} distinct ranked heads")
        pools[kind] = dict(zip(heads, [w / total for w in weights]))
    pools[TG.LOCUS] = dict(pools["P1"])
    return pools


def pool_file(ranking, ranking_sha256, k=40):
    return {"meta": {"rule": POOL_RULE, "k": k, "ranking_sha256": ranking_sha256,
                     "target_key": "nearmiss", "terms": ["attn"], "causal_inputs": False},
            "pools": rank_decay_pools(ranking, k)}


def read_pool_file(path, spec):
    record = json.loads(Path(path).read_text())
    meta, pools = record.get("meta", {}), record.get("pools")
    if meta.get("rule") != POOL_RULE or meta.get("target_key") != "nearmiss" or meta.get("terms") != ["attn"]:
        raise ValueError("not a locked patch-free A-attn pool file")
    expected = set(spec.pool_kinds) | ({TG.LOCUS} if spec.has_locus else set())
    if not isinstance(pools, dict) or set(pools) != expected:
        raise ValueError(f"A-attn pool kinds differ from {sorted(expected)}")
    for kind, pool in pools.items():
        expected_weights = [1.0 / (j + 1) for j in range(len(pool))]
        total = sum(expected_weights)
        if len(pool) != meta.get("k") or len(set(pool)) != len(pool):
            raise ValueError(f"{kind}: wrong pool size")
        if any(abs(w - e / total) > 1e-12 for w, e in zip(pool.values(), expected_weights)):
            raise ValueError(f"{kind}: pool weights are not fixed rank decay")
        if abs(sum(pool.values()) - 1.0) > 1e-12:
            raise ValueError(f"{kind}: pool is not normalized")
    return {kind: dict(pool) for kind, pool in pools.items()}


def choose_multiplier(candidates, target_ratio):
    if not candidates:
        raise ValueError("no multiplier candidate measurements")
    if target_ratio < 0 or any(ratio < 0 for ratio in candidates.values()):
        raise ValueError("loss ratios must be nonnegative")
    unknown = set(candidates) - set(CANDIDATES)
    if unknown:
        raise ValueError(f"unregistered multiplier candidates: {sorted(unknown)}")
    return min(candidates, key=lambda value: (round(abs(candidates[value] - target_ratio), 12), CANDIDATES.index(value)))


def select_stage_b(rows):
    def positive_primary(row):
        if "aattn_holm_p" in row:
            return row["gain_over_aattn"] > 0 and row["aattn_holm_p"] < 0.05
        return row["aattn_holm_low"] > 0
    eligible = [r for r in rows if r["gain_over_cot"] >= 0.10 and positive_primary(r)
                and r["task_micro_f1_diff"] >= -0.02]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (-r["gain_over_aattn"], r["lambda"]))["lambda"]
