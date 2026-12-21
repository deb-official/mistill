"""DT-014 run A: the target-key collision and its fix (mistill.targets KEY_MODES). CPU only, no model.

A code that names two earlier siblings which diverge from it at the SAME character (E11.9 after E11.65 and E11.71) gets
two P2C events at one position: one contrast per near-miss. The legacy key (kind, code, mention_index, anchor) is the
same for both, `align` keeps the teacher's last row, and every student row of the group is compared with that row. These
tests pin (1) that the legacy behaviour is unchanged by the fix, (2) that the `nearmiss` key is one-to-one and matches
each student row to the teacher row of the same contrast, so the loss is zero at exact agreement (which the legacy key
is not), and (3) that a cross-tokenizer student takes the competitor of the right near-miss.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _toktoys import CharTok, DigitTok  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.buckets import build_buckets, token_bucket  # noqa: E402
from mistill.events import Inventory, extract_events  # noqa: E402
from mistill.prompts import build_prompt  # noqa: E402

INV = [("E11.65", "T2DM with hyperglycemia"), ("E11.71", "T2DM with microvascular"), ("E11.9", "T2DM w/o complications"),
       ("N18.1", "CKD stage 1"), ("N18.9", "CKD unspecified"), ("I10", "Hypertension")]
NOTE = " ".join(f"w{i}" for i in range(30))
TRACE = ("Consider E11.65 first. " + "x " * 10 + "Or E11.71 perhaps. " + "y " * 10 + "N18.1 then N18.9 fits. "
         + "z " * 10 + "Finally E11.9 is right.")
L, H, D, d, V = 3, 4, 12, 3, 6000


def _note(tok, mode="char"):
    prompt, _ = build_prompt(INV, NOTE)
    full = prompt + TRACE
    buckets = build_buckets(prompt, TRACE)
    inv = Inventory([c for c, _ in INV], tok, mode=mode)
    ev, _ = extract_events(TRACE, tok, inv, gold=["E11.9"], seed=0)
    toff = tok.encode(TRACE).offsets
    mev = M.teacher_events(ev, toff, len(prompt), buckets, full)
    off = [(i, i + 1) for i in range(len(prompt))] + [(a + len(prompt), b + len(prompt)) for a, b in toff]
    return prompt, full, buckets, mev, off


@pytest.fixture(scope="module")
def teacher():
    prompt, full, buckets, mev, off = _note(CharTok())
    plan = TG.build_plan(mev, off, text=full, window=4, lo=len(prompt))
    torch.manual_seed(0)
    K = len(off)
    att = {l: torch.softmax(torch.randn(H, K, K) * 2, -1) for l in range(L)}
    z = {l: torch.randn(K, H * d) for l in range(L)}
    logits = torch.randn(K, V)
    U = torch.randn(V, D)
    W_O = {l: torch.randn(D, H * d) for l in range(L)}
    pools = {k: {l: torch.full((H,), 1.0 / (H * L)) for l in range(L)} for k in ("P1", "P2", "P2C", TG.LOCUS)}
    tb = torch.tensor(token_bucket(off, buckets))
    n_base = len(buckets)
    fwd = dict(z_fn=lambda l, p: z[l][p], W_by_layer=W_O, U=U, logits_fn=lambda p: logits[p], n_heads=H)
    tgt = {ph: TG.phase_targets(plan, ph, pools, lambda l, p: att[l][:, p], tb, off, n_base, **fwd) for ph in ("P1", "P2")}
    # the record precompute_targets.py stores (rows, legacy keys, events with canonical spans)
    rec = {"events": [{"kind": e.kind, "code": e.code, "mention_index": e.mention_index, "char_index": e.char_index,
                       "anchor": e.anchor, "q": e.q, "target_id": e.target_id, "competitor_ids": list(e.competitor_ids),
                       "spans": e.spans} for e in plan.events],
           "phases": {ph: {"rows": [(r.pos, r.pool, r.ev, r.w) for r in plan.rows[ph]], "keys": TG.row_keys(plan, ph),
                           "p": tgt[ph].p, "m": tgt[ph].m, "c": tgt[ph].c} for ph in ("P1", "P2")}}
    return dict(plan=plan, rec=rec, tgt=tgt, att=att, pools=pools, tb=tb, off=off, n_base=n_base, fwd=fwd, full=full,
                prompt=prompt)


def _group(plan):
    """The P2C events of E11.9 (one per earlier sibling), all at one position."""
    return [i for i, e in enumerate(plan.events) if e.kind == "P2C" and e.code == "E11.9"]


def test_the_synthetic_note_has_a_collision(teacher):
    plan = teacher["plan"]
    g = _group(plan)
    assert len(g) == 2, "E11.9 should have one P2C event per earlier sibling (E11.65, E11.71)"
    e1, e2 = (plan.events[i] for i in g)
    assert e1.anchor == e2.anchor and e1.q == e2.q
    assert e1.competitor_ids != e2.competitor_ids                       # '6' vs '7': different contrasts
    assert e1.spans["N"] != e2.spans["N"]                               # different near-misses
    legacy = TG.row_keys(plan, "P2")
    assert TG.duplicate_keys(legacy), "legacy keys must collide on this note"
    assert not TG.duplicate_keys(TG.row_keys(plan, "P2", "nearmiss"))
    assert not TG.duplicate_keys(TG.row_keys(plan, "P1", "nearmiss"))


def test_legacy_mode_is_unchanged(teacher):
    plan, rec = teacher["plan"], teacher["rec"]
    for ph in ("P1", "P2"):
        old = [(plan.events[r.ev].kind, plan.events[r.ev].code, plan.events[r.ev].mention_index,
                plan.events[r.ev].anchor, r.w) for r in plan.rows[ph]]
        assert TG.row_keys(plan, ph) == old                              # the pre-DT-014 formula
        assert TG.stored_row_keys(rec["phases"][ph], rec["events"]) == [tuple(k) for k in rec["phases"][ph]["keys"]]
    # align keeps the LAST teacher row of a repeated key (the documented legacy behaviour)
    kt = TG.row_keys(plan, "P2")
    it, is_ = TG.align(kt, kt)
    g = _group(plan)
    rows_g = [j for j, r in enumerate(plan.rows["P2"]) if r.ev in g]
    assert len({it[is_.index(j)] for j in rows_g}) == 1 and it[is_.index(rows_g[0])] == max(rows_g)
    assert len(set(it)) < len(kt)                                        # some teacher rows are never used


def test_stored_keys_rebuild_and_check(teacher):
    rec = teacher["rec"]
    st = rec["phases"]["P2"]
    nm = TG.stored_row_keys(st, rec["events"], "nearmiss")
    assert nm == TG.row_keys(teacher["plan"], "P2", "nearmiss")
    assert [k[:4] + k[5:] for k in nm] == [tuple(k) for k in st["keys"]]   # legacy part preserved, w last
    bad = dict(st, keys=[list(k) for k in st["keys"]])
    bad["keys"][0][1] = "Z99.9"
    with pytest.raises(ValueError):
        TG.stored_row_keys(bad, rec["events"], "nearmiss")
    with pytest.raises(ValueError):
        TG.event_key("P2C", "E11.9", 0, 1, {}, "bogus")


def test_strict_align_refuses_repeats(teacher):
    kt = TG.row_keys(teacher["plan"], "P2")
    with pytest.raises(ValueError):
        TG.align(kt, kt, strict=True)
    kn = TG.row_keys(teacher["plan"], "P2", "nearmiss")
    it, is_ = TG.align(kn, kn, strict=True)
    assert it == is_ == list(range(len(kn)))                           # one-to-one, every teacher row used


def _student_side(teacher, plan_s):
    """The same-tokenizer student, reading EXACTLY the teacher's attention / writes / logits: its targets equal the
    teacher's row for row, so a correct alignment gives a zero loss."""
    t = teacher
    return {ph: TG.phase_targets(plan_s, ph, t["pools"], lambda l, p: t["att"][l][:, p], t["tb"], t["off"], t["n_base"],
                                 **t["fwd"]) for ph in ("P1", "P2")}


def _aligned_loss(teacher, plan_s, s_tgt, mode):
    rec = teacher["rec"]
    out = {}
    for ph in ("P1", "P2"):
        st = rec["phases"][ph]
        kt, ks = TG.stored_row_keys(st, rec["events"], mode), TG.row_keys(plan_s, ph, mode)
        rows_t = [TG.Row(*r) for r in st["rows"]]
        strict = mode != "legacy"
        it, is_ = TG.align(kt, ks, strict)
        et, es = TG.align(TG.event_keys(kt, rows_t), TG.event_keys(ks, plan_s.rows[ph]), strict)
        tp = M.PhaseTargets(p=st["p"], m=st["m"], c=st["c"])
        out[ph] = (TG.restrict(tp, it, et), TG.restrict(s_tgt[ph], is_, es), it, is_)
    return out


def test_nearmiss_zero_loss_at_agreement_legacy_not(teacher):
    rec, full, prompt = teacher["rec"], teacher["full"], teacher["prompt"]
    # the student's plan is built from the STORED events, as MechArm.events_of does
    evs = [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"], char_index=e["char_index"],
                       anchor=e["anchor"], target_id=e["target_id"], competitor_ids=list(e["competitor_ids"]),
                       spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}) for e in rec["events"]]
    plan_s = TG.build_plan(evs, teacher["off"], text=full, window=4, lo=len(prompt))
    s_tgt = _student_side(teacher, plan_s)
    new = _aligned_loss(teacher, plan_s, s_tgt, "nearmiss")
    old = _aligned_loss(teacher, plan_s, s_tgt, "legacy")
    terms = ("attn", "write", "inter")
    # P1 has no near-miss: identical under both keys, zero loss either way
    assert new["P1"][2] == old["P1"][2] and M.phase_loss(*new["P1"][:2], terms)[0] < 1e-6
    # P2: the student row count is the same under both keys (only the teacher row each is compared with changes) ...
    assert len(new["P2"][3]) == len(old["P2"][3]) == len(plan_s.rows["P2"])
    # ... every teacher row is used once under nearmiss, not under legacy
    assert sorted(new["P2"][2]) == list(range(len(rec["phases"]["P2"]["rows"])))
    assert len(set(old["P2"][2])) < len(old["P2"][2])
    l_new = M.phase_loss(*new["P2"][:2], terms)[0]
    l_old, parts_old = M.phase_loss(*old["P2"][:2], terms)
    assert l_new < 1e-6, f"nearmiss key: loss {float(l_new)} at exact agreement"
    assert l_old > 1e-4 and parts_old["write"] > 1e-4, "legacy key: the group's first row is compared with the last row's target"


def test_cross_tokenizer_student_takes_its_own_near_miss(teacher):
    """SmolLM3-like student (digits merged; token-mode events): its own ids are matched per near-miss."""
    rec, full, prompt = teacher["rec"], teacher["full"], teacher["prompt"]
    _, _, _, mev_s, off_s = _note(DigitTok(), mode="token")
    own = {}
    for o in mev_s:
        own.setdefault((o.kind, o.code, o.mention_index, o.anchor), []).append(o)
    evs = [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"], char_index=e["char_index"],
                       anchor=e["anchor"], target_id=e["target_id"], competitor_ids=list(e["competitor_ids"]),
                       spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}) for e in rec["events"]]
    grp = [e for e in evs if e.kind == "P2C" and e.code == "E11.9"]
    cands = own[(grp[0].kind, grp[0].code, grp[0].mention_index, grp[0].anchor)]
    assert len(cands) == 2 and cands[0].competitor_ids != cands[1].competitor_ids
    tok = DigitTok()
    picked = [TG.match_own_event(e, cands, "nearmiss", full) for e in grp]
    assert picked[0] is not picked[1]
    for e, o in zip(grp, picked):
        # the own event's near-miss mention covers the teacher event's near-miss characters
        ct = {i for a, b in e.spans["N"] for i in range(a, b) if not full[i].isspace()}
        co = {i for a, b in o.spans["N"] for i in range(a, b) if not full[i].isspace()}
        assert ct <= co or co <= ct
        sib = full[min(a for a, _ in e.spans["N"]):max(b for _, b in e.spans["N"])].strip()
        cid = o.competitor_ids[0]
        # the competitor token is the near-miss's diverging token in the student's own vocabulary
        assert tok.encode(sib).ids.count(cid) == 1, (sib, cid)
    assert {id(TG.match_own_event(e, cands, "legacy", full)) for e in grp} == {id(cands[-1])}   # legacy: the last, for both
    # an event without a near-miss keeps the single candidate; no shared character -> no match
    p1 = next(e for e in evs if e.kind == "P1")
    c1 = own[(p1.kind, p1.code, p1.mention_index, p1.anchor)]
    assert TG.match_own_event(p1, c1, "nearmiss", full) is c1[0]
    far = M.MechEvent("P2C", "E11.9", 0, 4, grp[0].anchor, spans={"N": [(0, 3)]})
    assert TG.match_own_event(far, cands, "nearmiss", full) is None
