import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from _toktoys import CharTok, DigitTok  # noqa: E402
from mistill import aattn as AA  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.buckets import token_bucket  # noqa: E402
from mistill.events import Inventory  # noqa: E402
from mistill.prompts import build_prompt  # noqa: E402
from mistill.tasks import get_task  # noqa: E402

INV = [("E11.65", "T2DM with hyperglycemia"), ("E11.71", "T2DM with microvascular"), ("E11.9", "T2DM w/o complications"),
       ("N18.1", "CKD stage 1"), ("N18.9", "CKD unspecified"), ("I10", "Hypertension")]
NOTE = " ".join(f"w{i}" for i in range(30))
TRACE = ("Consider E11.65 first. " + "x " * 10 + "Or E11.71 perhaps. " + "y " * 10 + "N18.1 then N18.9 fits. "
         + "z " * 10 + "Finally E11.9 is right.")


def events(tok, mode):
    task = get_task("icd")
    prompt, _ = build_prompt(INV, NOTE)
    inv = Inventory([code for code, _ in INV], tok, mode=mode)
    own = AA.extract_events(task, tok, inv, prompt, TRACE, ["E11.9"], 0, "synthetic")
    offsets = [(i, i + 1) for i in range(len(prompt))]
    offsets += [(a + len(prompt), b + len(prompt)) for a, b in tok.encode(TRACE).offsets]
    return prompt, own, offsets


def record(prompt, own, offsets):
    plan = TG.build_plan(own, offsets, text=prompt + TRACE, window=4, lo=len(prompt))
    evs = [{"kind": e.kind, "code": e.code, "mention_index": e.mention_index, "char_index": e.char_index,
            "anchor": e.anchor, "q": e.q, "target_id": e.target_id, "competitor_ids": list(e.competitor_ids),
            "spans": e.spans} for e in plan.events]
    phases = {}
    for phase, rows in plan.rows.items():
        phases[phase] = {"rows": [(r.pos, r.pool, r.ev, r.w) for r in rows], "keys": TG.row_keys(plan, phase),
                         "p": torch.zeros(len(rows), 20), "m": torch.zeros(len(plan.event_rows(phase))),
                         "c": torch.zeros(len(plan.event_rows(phase)))}
    return {"n_prompt": len(prompt), "n_base": 10, "events": evs, "phases": phases}


def test_shared_plans_and_cross_tokenizer_weights():
    task = get_task("icd")
    prompt, teacher, off_t = events(CharTok(), "char")
    _, student, off_s = events(DigitTok(), "token")
    rec = record(prompt, teacher, off_t)
    plan_t, plan_s, matched = AA.shared_plans(teacher, student, off_t, off_s, len(prompt), len(prompt),
                                               prompt + TRACE, 4, task.spec)
    assert len(plan_t.events) == len(plan_s.events) <= matched
    assert matched == len(teacher)
    assert [r.pos for r in plan_t.rows["P2"]] != [r.pos for r in plan_s.rows["P2"]]
    assert TG.row_keys(plan_t, "P2", "nearmiss") == TG.row_keys(plan_s, "P2", "nearmiss")
    weights, counts = AA.aligned_event_weights(rec, student, off_s, len(prompt), len(off_s) - len(prompt),
                                               prompt + TRACE, 4, task.spec, 3.0)
    assert counts["matched_events"] == matched and counts["shared_rows"] > 0
    assert counts["weighted_positions"] < counts["shared_rows"]
    assert set(weights.unique().tolist()) == {1.0, 3.0}
    for phase in task.spec.loss_phases:
        for row, key in zip(plan_s.rows[phase], TG.row_keys(plan_s, phase, "nearmiss")):
            if key in set(TG.stored_row_keys(rec["phases"][phase], rec["events"], "nearmiss")):
                assert weights[row.pos - len(prompt)] == 3.0


def test_same_tokenizer_weights_match_existing_control(tmp_path):
    from train_student import event_weights
    task = get_task("icd")
    prompt, teacher, offsets = events(CharTok(), "char")
    rec = record(prompt, teacher, offsets)
    torch.save(rec, tmp_path / "synthetic.mech.pt")
    args = SimpleNamespace(mech_targets=str(tmp_path), event_weight=4.0)
    old = event_weights(args, "synthetic", len(offsets) - len(prompt), len(prompt), "cpu")
    new, _ = AA.aligned_event_weights(rec, teacher, offsets, len(prompt), len(offsets) - len(prompt),
                                      prompt + TRACE, 4, task.spec, 4.0)
    assert torch.equal(old, new)


def test_rank_decay_pools_and_no_causal_inputs(tmp_path):
    from train_student import MechArm
    ranking = {kind: [f"L{layer}H{head}" for layer in range(2) for head in range(20)] for kind in ("P1", "P2", "P2C")}
    path = tmp_path / "pools.json"
    path.write_text(json.dumps(AA.pool_file(ranking, "0" * 64)))
    pools = AA.read_pool_file(path, get_task("icd").spec)
    assert list(pools["P1"]) == ranking["P1"]
    assert pools["P1"]["L0H0"] > pools["P1"]["L0H1"]
    assert abs(sum(pools["P1"].values()) - 1.0) < 1e-12
    assert pools["locus"] == pools["P1"]
    target = tmp_path / "targets"
    target.mkdir()
    (target / "mech_config.json").write_text(json.dumps({"window": 4, "k": 40, "model": "teacher"}))
    blocks = [SimpleNamespace(self_attn=SimpleNamespace(o_proj=torch.nn.Linear(40, 40))) for _ in range(2)]
    model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=20, num_hidden_layers=2), model=SimpleNamespace(layers=blocks))
    args = SimpleNamespace(window=-1, terms="attn", phases="both", lambda_p1=0.01, lambda_p2=0.01,
                           positions="events", row_chunk=128, write_norm="none", target_key="nearmiss", mem_debug=False,
                           seed=0, pool_seed=0, k=40, tau_scale=1.0, heads="attn_mass", pool_file=str(path))
    arm = MechArm(target, "", "", model, args, task=get_task("icd"))
    assert arm.pool_source.startswith("attention_mass:") and arm.raw["P1"] == pools["P1"]
    with pytest.raises(ValueError, match="forbids causal"):
        MechArm(target, "nonexistent-causal-input.json", "", model, args, task=get_task("icd"))
    args.terms = "attn,inter"
    with pytest.raises(ValueError, match="requires"):
        MechArm(target, "", "", model, args, task=get_task("icd"))


def test_attention_only_target_never_calls_margin_functions():
    task = get_task("icd")
    prompt, own, offsets = events(CharTok(), "char")
    plan = TG.build_plan(own, offsets, text=prompt + TRACE, window=4, lo=len(prompt))
    buckets = task.build_buckets(prompt, TRACE)
    base_tb = torch.tensor(token_bucket(offsets, buckets))
    att = torch.softmax(torch.randn(2, len(offsets), len(offsets)), -1)
    pools = {kind: {0: torch.full((2,), 0.5)} for kind in ("P1", "P2", "P2C", "locus")}
    def forbidden(*args):
        raise AssertionError("margin/write computation was called")
    for phase in task.spec.loss_phases:
        out = TG.phase_targets(plan, phase, pools, lambda layer, pos: att[:, pos], base_tb, offsets, len(buckets),
                               terms=("attn",), z_fn=forbidden, logits_fn=forbidden)
        assert out.p.shape[0] == len(plan.rows[phase]) and not torch.count_nonzero(out.c)


def test_multiplier_and_stage_b_rules():
    assert AA.choose_multiplier({1.5: 0.1, 2.0: 0.3, 3.0: 0.8}, 0.2) == 1.5
    with pytest.raises(ValueError):
        AA.choose_multiplier({5.0: 0.2}, 0.2)
    row = {"lambda": 0.01, "gain_over_cot": 0.12, "gain_over_aattn": 0.04,
           "aattn_holm_low": 0.01, "task_micro_f1_diff": -0.01}
    other = dict(row, **{"lambda": 0.03, "gain_over_aattn": 0.05})
    assert AA.select_stage_b([row, other]) == 0.03
    assert AA.select_stage_b([dict(row, gain_over_cot=0.09), dict(other, task_micro_f1_diff=-0.021)]) is None
    assert AA.select_stage_b([dict(row, aattn_holm_low=0.0)]) is None
    p_row = dict(row, aattn_holm_p=0.02)
    assert AA.select_stage_b([p_row]) == 0.01
    assert AA.select_stage_b([dict(p_row, aattn_holm_p=0.05)]) is None
    assert AA.select_stage_b([dict(p_row, gain_over_aattn=0.0)]) is None
