"""DT-015 (PLAN/DT-015-PLACEBO-R6.md): run C's placebo placement + trainer mapping and run E's new measurement pieces,
on synthetic inputs only (no note text, no model weights)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt015"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import placebo as PL  # noqa: E402
from _toktoys import CharTok, DigitTok  # noqa: E402
from mistill import mech as M  # noqa: E402

TRACE = ("The patient was seen today and the history was reviewed with care by the team on the ward and the notes "
         "were read in full before any decision was made about the plan going forward. Chronic kidney disease is "
         "coded as N18.9 here. After that the patient aged 72 was stable and the plan was discussed with the family "
         "at length and agreed by all of the people who were present in the room at that time and later. Then the "
         "anaemia is coded as D63.1 as well and the remaining prose continues for a while so that there is room for "
         "placebo rows far away from every code in the trace text of this synthetic note.")


def offs(tok, text):
    return [tuple(o) for o in tok.encode(text).offsets]


# ------------------------------------------------------------------ run C: placement
def test_code_tokens_cover_codes():
    o = offs(CharTok(), TRACE)
    ct = PL.code_tokens(TRACE, o)
    for code in ("N18.9", "D63.1"):
        a = TRACE.index(code); b = a + len(code)
        covered = {i for i, (s, e) in enumerate(o) if e > a and s < b}
        assert covered and covered <= ct
    # nothing outside a code is flagged
    spans = [(TRACE.index(c), TRACE.index(c) + 5) for c in ("N18.9", "D63.1")]
    for i in ct:
        s, e = o[i]
        assert any(e > a and s < b for a, b in spans)


def test_group_of():
    assert PL.group_of(20, "P1", 8) == list(range(12, 22))
    assert PL.group_of(20, "P2", 8) == [20, 21]
    assert PL.group_of(20, "P2C", 8) == [20, 21]


@pytest.mark.parametrize("gap", [8, 16])
def test_eligible_far_from_codes_and_realized(gap):
    o = offs(CharTok(), TRACE)
    codes = PL.code_tokens(TRACE, o)
    for kind, W in (("P1", 8), ("P2", 0)):
        el = PL.eligible_positions(TRACE, o, codes, kind, 8, gap)
        assert el, kind
        for qr in el:
            g = PL.group_of(qr, kind, 8)
            assert min(abs(c - p) for c in codes for p in g) > gap
            a = PL.anchor_after(TRACE, o, qr)
            assert PL.realized(TRACE, o, a, W) == qr
            assert M.decides_at(o, qr, a, TRACE)


def test_student_tokenizer_restricts_eligibility():
    """A position whose anchor splits a merged digit run for the student is not eligible when the student is listed."""
    t, s = offs(CharTok(), TRACE), offs(DigitTok(), TRACE)
    codes = PL.code_tokens(TRACE, t)
    alone = PL.eligible_positions(TRACE, t, codes, "P2", 8, 8)
    both = PL.eligible_positions(TRACE, t, codes, "P2", 8, 8, students=[s])
    assert set(both) <= set(alone) and len(both) < len(alone)
    for qr in both:
        a = PL.anchor_after(TRACE, t, qr)
        assert PL.realized(TRACE, s, a, 0) is not None


def test_place_nearest_disjoint_tie_reuse_missing():
    el = {"P1": [30, 50, 90], "P2": [10, 12, 14, 20, 40], "P2C": [10, 12, 14, 20, 40]}
    src = [(0, "P2", 11), (1, "P2", 11), (2, "P1", 45), (3, "P2C", 39), (4, "P2", 13)]
    pos, st = PL.place(src, el, window=8)
    assert pos[2] == 50                      # P1 first: nearest P1 position to 45 (50: |5| < 30: |15|)
    assert pos[0] == 10                      # tie 10 vs 12 at distance 1: the earlier
    assert pos[1] == 12                      # 10's group {10, 11} used; next nearest free
    assert pos[3] == 40
    assert pos[4] == 14
    groups = [set(PL.group_of(pos[i], k, 8)) for i, k, _ in src]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert not groups[i] & groups[j]
    assert {k: st[k] for k in ("n", "placed", "reused", "missing")} == {"n": 5, "placed": 5, "reused": 0, "missing": 0}
    # exhaustion -> reuse of the nearest; empty -> missing
    pos2, st2 = PL.place([(0, "P2", 5), (1, "P2", 5), (2, "P1", 5)], {"P2": [6], "P1": []}, window=8)
    assert pos2 == {0: 6, 1: 6} and st2["reused"] == 1 and st2["missing"] == 1


def test_placebo_events_move_anchor_keep_rest():
    ev = [{"kind": "P2", "code": "N18.9", "mention_index": 0, "char_index": 1, "anchor": 500, "q": 120,
           "target_id": 7, "competitor_ids": [8], "spans": {"a": [[1, 2]]}},
          {"kind": "P1", "code": "N18.9", "mention_index": 0, "char_index": 0, "anchor": 499, "q": 119,
           "target_id": 9, "competitor_ids": [], "spans": {}}]
    out = PL.placebo_events(ev, {0: 30}, {0: 333}, n_prompt=100)
    assert len(out) == 1
    d = out[0]
    assert d["anchor"] == 333 and d["q"] == 130 and d["source_anchor"] == 500 and d["source_q"] == 120
    assert {k: d[k] for k in ("kind", "code", "mention_index", "char_index", "spans")} == \
        {k: ev[0][k] for k in ("kind", "code", "mention_index", "char_index", "spans")}
    assert ev[0]["anchor"] == 500            # the source record is not mutated


# ------------------------------------------------------------------ run C: the trainer's student mapping
def test_student_events_by_source_anchor():
    TPL = pytest.importorskip("train_placebo")
    mk = lambda kind, code, mi, a, t=1: M.MechEvent(kind=kind, code=code, mention_index=mi, char_index=0, anchor=a,
                                                     target_id=t, competitor_ids=[t + 1], spans={})
    evs = [mk("P2", "N18.9", 0, 900), mk("P2", "D63.1", 0, 910), mk("P1", "N18.9", 0, 920)]
    src = [100, 200, 300]
    own = {("P2", "N18.9", 0, 100): mk("P2", "N18.9", 0, 100, t=50), ("P1", "N18.9", 0, 300): mk("P1", "N18.9", 0, 300, t=60)}
    out = TPL.student_events(evs, src, own)
    assert [e.anchor for e in out] == [900, 920]          # the placebo anchor is kept
    assert [e.target_id for e in out] == [50, 60]          # the student's own ids
    assert TPL.student_events(evs, src, None) == evs


# ------------------------------------------------------------------ run E
def test_lm_random_layer_matched():
    KE = pytest.importorskip("knockin_e")
    H = 8
    G = np.array([3 * H + 1, 3 * H + 2, 5 * H + 0, 3 * H + 7, 1 * H + 4, 0, 9])
    for seed in range(20):
        r = KE.lm_random(G, 5, H, np.random.default_rng(seed))
        assert [j // H for j in r] == [j // H for j in G[:5]]
        assert not set(r.tolist()) & set(G[:5].tolist())
        assert len(set(r.tolist())) == 5
    a = KE.lm_random(G, 5, H, np.random.default_rng(1)); b = KE.lm_random(G, 5, H, np.random.default_rng(1))
    assert (a == b).all()
    with pytest.raises(ValueError):
        KE.lm_random(np.array([0, 1]), 2, 2, np.random.default_rng(0))


def test_etap_trace_mean_matches_manual():
    KE = pytest.importorskip("knockin_e")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from mistill.intervene import out_proj_module
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=128, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).eval()
    x = torch.randint(0, 200, (1, 30)); lo = 18
    seen = {}
    hs = [out_proj_module(m, l).register_forward_pre_hook(lambda mod, a, l=l: seen.__setitem__(l, a[0].detach().clone()))
          for l in range(3)]
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    tap = KE.ETap(m); tap.attach(); tap.reset_means(); tap.mean_lo = lo
    with tap.capturing_mean(), torch.no_grad():
        m(x)
    for l in range(3):
        tap.mu_source = "all"
        assert torch.allclose(tap.mu(l), seen[l][0].float().mean(0), atol=1e-5)
        tap.mu_source = "trace"
        assert torch.allclose(tap.mu(l), seen[l][0, lo:].float().mean(0), atol=1e-5)
    tap.reset_means(); tap.mu_source = "trace"
    with pytest.raises(RuntimeError):
        tap.mu(0)
    tap.detach()


def test_top_letter_and_exact_half():
    NT = pytest.importorskip("null_top")
    lg = torch.zeros(50); lg[7] = 3.0; lg[9] = 5.0; lg[11] = 4.0; lg[30] = 9.0   # 30 is not a letter id
    t, comps = NT.top_letter(lg, [11, 7, 9])
    assert t == 9 and comps == [7, 11]
    assert NT.exact_half([4, 5, 6, 7, 8]) == {4, 5}       # round(2.5) = 2 (banker's), as attribute_heads
    assert NT.exact_half([1, 2, 3, 4]) == {1, 2}
    assert NT.exact_half([]) == set()


def test_rerank_contrast_and_schema():
    RN = pytest.importorskip("rerank_null")
    rng = np.random.default_rng(0)
    n, H = 30, 12
    raw = rng.normal(size=(n, H)); raw[:, 3] += 2.0; raw[:, 7] += 1.0
    nul = rng.normal(scale=0.1, size=(n, H))
    Ic, lo, hi, p, order = RN.contrast(raw, nul)
    assert np.allclose(Ic, (raw - nul).mean(0)) and order[0] == 3 and order[1] == 7
    labels = [f"L{j // 4}H{j % 4}" for j in range(H)]
    rec = RN.sets_record(labels, Ic, lo, hi, p, order)
    assert rec["ranking_contrast"][:2] == [labels[3], labels[7]]
    assert len(rec["I_contrast"]) == H and set(rec["weights"]) == {str(k) for k in RN.BINS}
    assert abs(sum(rec["weights"]["3"]["w"].values()) - 1) < 1e-9
    assert RN.overlap(rec["ranking_contrast"], rec["ranking_contrast"][::-1], 3) == 0


# ------------------------------------------------------------------ run E: the reader
def test_read_e_note_stats_floor_and_flips():
    RE = pytest.importorskip("read_e")
    recs = [{"event": 0, "kind": "P1", "config": "clean", "margin": 0.2, "am": True},
            {"event": 0, "kind": "P1", "config": "corr", "margin": -3.0},
            {"event": 0, "kind": "P1", "config": "all", "margin": 2.0},
            {"event": 0, "kind": "P1", "k": 8, "config": "nec_all_global", "margin": -0.8, "am": False},
            {"event": 0, "kind": "P1", "k": 8, "config": "ki_global", "margin": 0.5},
            {"event": 1, "kind": "P1", "config": "clean", "margin": 4.0, "am": True},
            {"event": 1, "kind": "P1", "k": 8, "config": "nec_all_global", "margin": 2.0, "am": True}]
    s = RE.note_stats(recs)[("P1", 8, "nec_all_global")]
    assert s["nec_raw"] == pytest.approx(np.mean([(0.2 + 0.8) / 0.2, 2.0 / 4.0]))
    assert s["nec_floor"] == pytest.approx(np.mean([1.0 / 1.0, 2.0 / 4.0]))
    assert s["ros"] == pytest.approx((1.0 + 2.0) / (1.0 + 4.0))
    assert s["flips"] == pytest.approx(0.5)
    ki = RE.note_stats(recs)[("P1", 8, "ki_global")]["ki"]
    assert ki == pytest.approx((0.5 + 3.0) / 5.0)
    assert RE.sign_p(10, 10) < 0.01 and RE.sign_p(5, 10) == 1.0


def test_place_reuse_never_duplicates_a_key():
    """Amendment 2026-12-19: a reused position never receives a second event with the same (kind, code, mention)."""
    el = {"P2": [10, 30], "P2C": [10, 30]}
    k = ("P2", "N18.9", 0)
    src = [(0, "P2", 10, k), (1, "P2", 11, k), (2, "P2", 12, k), (3, "P2", 9, ("P2", "D63.1", 0))]
    pos, st = PL.place(src, el, window=8)
    assert pos[3] == 10 and pos[0] == 30                 # q 9 first takes 10; q 10 then takes the free 30
    assert pos[1] == 10                                  # reused: 10 holds only D63.1's key
    assert 2 not in pos and st["missing"] == 1           # both positions hold N18.9's key: not placed
    assert st["reused"] == 1



def test_group_sources_keeps_duplicate_keys_together():
    """Amendment 3: events sharing (kind, code, mention, anchor) are one placement unit."""
    ev = [{"kind": "P2", "code": "N18.9", "mention_index": 0, "anchor": 50, "q": 110},
          {"kind": "P2", "code": "N18.9", "mention_index": 0, "anchor": 50, "q": 110},
          {"kind": "P2C", "code": "N18.9", "mention_index": 0, "anchor": 50, "q": 110},
          {"kind": "P1", "code": "N18.9", "mention_index": 0, "anchor": 49, "q": 109},
          {"kind": "NULL", "code": "", "mention_index": 0, "anchor": 10, "q": 70}]
    src, mem = PL.group_sources(ev, n_prompt=100)
    assert mem == {0: [0, 1], 2: [2], 3: [3]}
    assert sorted(s[:3] for s in src) == [(0, "P2", 10), (2, "P2C", 10), (3, "P1", 9)]


def _plan_rows(events, anchors_q, window=2):
    """(keys, rows) the way targets.build_plan lays them out, for synthetic events at given q."""
    keys, rows = [], []
    for i, (e, q) in enumerate(zip(events, anchors_q)):
        if e["kind"] == "P1":
            for j in range(window):
                keys.append((e["kind"], e["code"], e["mention_index"], e["anchor"], j - window)); rows.append((q - window + j, "locus", i, j - window))
        keys.append((e["kind"], e["code"], e["mention_index"], e["anchor"], 0)); rows.append((q, e["kind"], i, 0))
    return keys, rows


def test_match_pairs_equal_under_group_move_and_unequal_when_split():
    MC = pytest.importorskip("match_check")
    mk = lambda kind, code, a, ci, t: {"kind": kind, "code": code, "mention_index": 0, "anchor": a, "char_index": ci,
                                       "target_id": t, "spans": {"x": [[ci, ci + 1]]}}
    ranked = [mk("P1", "N18.9", 40, 0, 1), mk("P2", "N18.9", 41, 1, 2), mk("P2", "N18.9", 41, 1, 3), mk("P2C", "D63.1", 60, 2, 4)]
    kt, rt = _plan_rows(ranked, [10, 11, 11, 20])
    # the student realizes everything but the P2C (cross-tokenizer drop)
    ks = [k for k in kt if k[0] != "P2C"]; rs = [r for k, r in zip(kt, rt) if k[0] != "P2C"]
    att = MC.pair_identities(kt, rt, ranked, ks, [r[1] for r in rs], [r[3] for r in rs])
    assert sum(att.values()) == 5                       # 2 locus + P1 + 2 P2 rows; the two P2 rows both take the LAST row
    # placebo: each group moved as a unit
    move = {40: 140, 41: 141, 60: 160}
    pl = [dict(e, anchor=move[e["anchor"]], source_anchor=e["anchor"]) for e in ranked]
    kp, rp = _plan_rows(pl, [50, 51, 51, 70])
    src = {(e["kind"], e["code"], e["mention_index"], e["anchor"]): e["source_anchor"] for e in pl}
    kps = [k for k in kp if k[0] != "P2C"]; rps = [r for k, r in zip(kp, rp) if k[0] != "P2C"]
    pla = MC.pair_identities(kp, rp, pl, kps, [r[1] for r in rps], [r[3] for r in rps], src)
    eq, st = MC.compare(att, pla)
    assert eq and st["pairs_att"] == st["pairs_pla"] == 5
    # the pre-amendment-3 design: the duplicate group split over two positions -> two keys, no last-row collapse
    pl2 = [dict(pl[0]), dict(pl[1]), dict(pl[2], anchor=151), dict(pl[3])]
    kp2, rp2 = _plan_rows(pl2, [50, 51, 61, 70])
    src2 = {(e["kind"], e["code"], e["mention_index"], e["anchor"]): e["source_anchor"] for e in pl2}
    kps2 = [k for k in kp2 if k[0] != "P2C"]; rps2 = [r for k, r in zip(kp2, rp2) if k[0] != "P2C"]
    pla2 = MC.pair_identities(kp2, rp2, pl2, kps2, [r[1] for r in rps2], [r[3] for r in rps2], src2)
    assert not MC.compare(att, pla2)[0]
