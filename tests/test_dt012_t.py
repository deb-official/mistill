"""DT-012 Part T (PLAN/DT-012-T.md): the target builders and the RandHeads-L pool, on synthetic targets only.

scripts/dt012/build_t_targets.py (T-even, T-shuffle, the T-equal / T-attn pools, RandHeads-L, the divergence guard)
and the CPU parts of scripts/dt012/t_teacher_pass.py (the ranking's reduction and merge)."""
import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt012"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import build_t_targets as BT  # noqa: E402
import t_teacher_pass as TP  # noqa: E402
from mistill import mech as M  # noqa: E402

N_BASE = 8
B = N_BASE + len(M.EVENT_BUCKETS)
EV_SLOTS = {name: N_BASE + i for i, name in enumerate(M.EVENT_BUCKETS)}


# ------------------------------------------------------------------ synthetic records
def synth_struct(seed=0, n_p2=3, n_p2c=4):
    """rows {phase: [(pos, pool, ev, w)]} and the matching structure {phase: [(reach, region)]}. P1: two events, one with
    a 3-row window; P2: n_p2 P2 events and n_p2c P2C events. Reach grows with the position; the event slots of a P2 / P2C
    event are reachable when present."""
    rng = random.Random(seed)
    rows = {"P1": [], "P2": []}; struct = {"P1": [], "P2": []}
    ev = 0
    for e, (pos, region) in enumerate(((40, [2, 3]), (60, [4]))):
        if e == 0:
            for j in range(3):
                rows["P1"].append((pos - 3 + j, "locus", ev, j - 3))
                struct["P1"].append((list(range(0, 6)), region))
        rows["P1"].append((pos, "P1", ev, 0)); struct["P1"].append((list(range(0, 6 + e)), region)); ev += 1
    for kind, n in (("P2", n_p2), ("P2C", n_p2c)):
        for _ in range(n):
            pos = rng.randint(70, 200)
            slots = [EV_SLOTS["self_line"], EV_SLOTS["S"], EV_SLOTS["prefix"]][: rng.randint(1, 3)]
            reach = sorted(set(range(0, N_BASE - rng.randint(0, 2))) | set(slots) | {EV_SLOTS["sibling_lines"]})
            rows["P2"].append((pos, kind, ev, 0)); struct["P2"].append((reach, slots)); ev += 1
    return rows, struct


def synth_record(seed=0, **kw):
    """A record laid out as precompute_targets writes one: p on each row's reachable buckets (fp16), m = the region
    mass of p at the event rows, c arbitrary."""
    rows, struct = synth_struct(seed, **kw)
    g = torch.Generator().manual_seed(seed)
    phases = {}
    for phase, rs in rows.items():
        p = torch.zeros(len(rs), B)
        for i, (reach, _) in enumerate(struct[phase]):
            p[i, reach] = torch.rand(len(reach), generator=g) + 0.05
        p = p / p.sum(1, keepdim=True)
        ev = [i for i, r in enumerate(rs) if r[3] == 0]
        m = torch.stack([p[i, struct[phase][i][1]].sum() for i in ev])
        c = torch.randn(len(ev), generator=g)
        keys = [("K", f"code{r[2]}", 0, 100 + r[2], r[3]) for r in rs]
        phases[phase] = {"p": p.half(), "m": m.float(), "c": c.float(), "rows": rs, "keys": keys}
    return {"phases": phases, "n_base": N_BASE, "n_buckets": B, "n_prompt": 10, "n_tokens": 300, "events": []}, struct


def event_idx(ph):
    return [i for i, r in enumerate(ph["rows"]) if r[3] == 0]


# ------------------------------------------------------------------ row_structure (the real bucket maps)
def test_row_structure_reads_each_events_own_map_and_the_causal_reach():
    # 20 tokens of 2 chars; base buckets: tokens 0-4 -> 1, 5-9 -> 2, 10-14 -> 3, 15-19 -> 4
    offsets = [(2 * t, 2 * t + 2) for t in range(20)]
    base_tb = torch.tensor([1 + t // 5 for t in range(20)])
    p1 = M.MechEvent("P1", "A01", 0, 0, 30, spans={"region": [(10, 20)]})                  # tokens 5-9 = bucket 2
    p2 = M.MechEvent("P2", "A01.1", 0, 4, 36, spans={"self_line": [(10, 14)], "S": [(20, 24)], "prefix": [(30, 34)]})
    rows = {"P1": [(14, "locus", 0, -1), (15, "P1", 0, 0)], "P2": [(17, "P2", 1, 0), (12, "P2", 1, 0)]}
    st = BT.row_structure(base_tb, offsets, [p1, p2], rows, n_base=5)
    reach, region = st["P1"][1]
    assert region == [2] and reach == [1, 2, 3, 4]                     # keys 0..15
    assert st["P1"][0][0] == [1, 2, 3]                                # the window row at 14 does not reach bucket 4
    reach, region = st["P2"][0]
    assert region == [5 + 0, 5 + 2, 5 + 4]                            # self_line, S, prefix slots
    assert {5, 7, 9} <= set(reach) and 2 in reach                    # tokens 7-9 stay in bucket 2
    reach12, _ = st["P2"][1]
    assert 9 not in reach12 and 7 in reach12                          # the prefix (tokens 15-16) is after position 12


def test_structure_check_passes_a_consistent_record_and_catches_a_wrong_structure():
    rec, struct = synth_record(1)
    assert BT.structure_check(rec, struct)[0] == 0
    wrong = {ph: [(reach[:-2], region) for reach, region in s] for ph, s in struct.items()}
    assert BT.structure_check(rec, wrong)[0] > 0
    wrong_region = {ph: [(reach, region[:1] if len(region) > 1 else [0]) for reach, region in s] for ph, s in struct.items()}
    assert BT.structure_check(rec, wrong_region)[0] > 0


# ------------------------------------------------------------------ T-even
MASS = {"P1": 0.1, "P2": 0.3, "P2C": 0.45}


def test_t_even_shapes_mass_support_and_kept_c():
    rec, struct = synth_record(2)
    for phase, ph in rec["phases"].items():
        new = BT.t_even_phase(ph, struct[phase], MASS)
        assert new["p"].shape == ph["p"].shape and new["p"].dtype == torch.float16
        assert new["m"].shape == ph["m"].shape and new["c"].shape == ph["c"].shape
        assert new["rows"] == ph["rows"] and new["keys"] == ph["keys"]
        assert torch.equal(new["c"], ph["c"].float())                           # the contribution signal is the ranked one
        p = new["p"].float()
        assert torch.allclose(p.sum(1), torch.ones(len(ph["rows"])), atol=2e-3)
        for i, (r, (reach, region)) in enumerate(zip(ph["rows"], struct[phase])):
            outside = [b for b in range(B) if b not in reach]
            assert float(p[i, outside].abs().sum()) == 0.0
            mass = MASS["P1" if r[1] == "locus" else r[1]]
            assert abs(float(p[i, region].sum()) - mass) < 2e-3                # window rows too (teacher-free)
            assert len({round(float(x), 4) for x in p[i, region]}) == 1         # even over the region
            others = [b for b in reach if b not in region]
            assert len({round(float(x), 4) for x in p[i, others]}) == 1         # even over the rest
        for j, i in enumerate(event_idx(ph)):
            assert abs(float(new["m"][j]) - MASS[ph["rows"][i][1]]) < 1e-6


def test_t_even_window_keep_and_edge_rows():
    rec, struct = synth_record(3)
    ph = rec["phases"]["P1"]
    new = BT.t_even_phase(ph, struct["P1"], MASS, window="keep")
    loc = [i for i, r in enumerate(ph["rows"]) if r[1] == "locus"]
    assert torch.equal(new["p"][loc], ph["p"][loc])
    assert torch.allclose(BT.even_row([0, 1, 2], [], 0.4, 5), torch.tensor([1 / 3, 1 / 3, 1 / 3, 0, 0]))
    assert torch.allclose(BT.even_row([1, 2], [1, 2], 0.4, 4), torch.tensor([0, 0.5, 0.5, 0]))
    with pytest.raises(ValueError):
        BT.even_row([], [1], 0.4, 4)


def test_ranked_mass_medians(tmp_path):
    for s in range(3):
        torch.save(synth_record(s)[0], tmp_path / f"n{s}.mech.pt")
    med = BT.ranked_mass_medians(sorted(tmp_path.glob("*.mech.pt")))
    allm = {k: [] for k in BT.EVENT_KINDS}
    for s in range(3):
        rec, _ = synth_record(s)
        for ph in rec["phases"].values():
            for j, i in enumerate(event_idx(ph)):
                allm[ph["rows"][i][1]].append(float(ph["m"][j]))
    for k in BT.EVENT_KINDS:
        assert abs(med[k] - float(torch.tensor(allm[k], dtype=torch.float64).median())) < 1e-12
        assert med["n_rows"][k] == len(allm[k])


# ------------------------------------------------------------------ T-shuffle
def shuffled(seed, rec, struct, m_mode="permute", donors="all", max_drop=0.10):
    out, stats = {}, {}
    for phase, ph in rec["phases"].items():
        out[phase], stats[phase] = BT.t_shuffle_phase(ph, struct[phase], lambda kind, _p=phase: BT.note_seed(seed, "n", _p, kind), m_mode,
                                                      donors, max_drop)
    return out, stats


def test_t_shuffle_is_a_permutation_within_kind():
    rec, struct = synth_record(4, n_p2=3, n_p2c=5)
    out, stats = shuffled(0, rec, struct)
    for phase, ph in rec["phases"].items():
        new = out[phase]
        ev = event_idx(ph)
        assert new["p"].shape == ph["p"].shape and new["m"].shape == ph["m"].shape and new["c"].shape == ph["c"].shape
        assert new["rows"] == ph["rows"] and new["keys"] == ph["keys"]
        for kind in {ph["rows"][i][1] for i in ev}:
            js = [j for j, i in enumerate(ev) if ph["rows"][i][1] == kind]
            assert sorted(float(ph["c"][j]) for j in js) == sorted(float(new["c"][j]) for j in js)       # same multiset, same kind
            assert sorted(float(ph["m"][j]) for j in js) == sorted(float(new["m"][j]) for j in js)
            if len(js) >= 2:
                perm = stats[phase]["perm"][kind]
                assert sorted(perm) == list(range(len(js))) and all(perm[a] != a for a in range(len(js)))   # a derangement
                for a, b in enumerate(perm):          # m and c travel together from one donor
                    assert float(new["c"][js[a]]) == float(ph["c"][js[b]]) and float(new["m"][js[a]]) == float(ph["m"][js[b]])
                    reach = struct[phase][ev[js[a]]][0]
                    want, _ = BT.carry_row(ph["p"][ev[js[b]]], reach)
                    assert torch.allclose(new["p"][ev[js[a]]].float(), want, atol=1e-3)
        loc = [i for i, r in enumerate(ph["rows"]) if r[1] == "locus"]
        assert torch.equal(new["p"][loc], ph["p"][loc])                                                 # window rows kept
        p = new["p"].float()
        for i, (reach, _) in enumerate(struct[phase]):
            assert float(p[i, [b for b in range(B) if b not in reach]].sum()) == 0.0
            assert abs(float(p[i].sum()) - 1) < 2e-3
    assert stats["P1"]["fixed_singletons"] == 0 and stats["P2"]["moved"] == 8


def test_t_shuffle_singletons_seeds_and_recompute():
    rec, struct = synth_record(5, n_p2=1, n_p2c=3)
    a, sa = shuffled(0, rec, struct); b, _ = shuffled(0, rec, struct); c, _ = shuffled(1, rec, struct)
    assert all(torch.equal(a[ph]["p"], b[ph]["p"]) and torch.equal(a[ph]["c"], b[ph]["c"]) for ph in a)   # a function of the seed
    assert sa["P2"]["fixed_singletons"] == 1
    j_single = [j for j, i in enumerate(event_idx(rec["phases"]["P2"])) if rec["phases"]["P2"]["rows"][i][1] == "P2"][0]
    assert float(a["P2"]["c"][j_single]) == float(rec["phases"]["P2"]["c"][j_single])
    rec7, struct7 = synth_record(7, n_p2=6, n_p2c=6)
    differs = any(not torch.equal(shuffled(s, rec7, struct7)[0]["P2"]["c"], shuffled(0, rec7, struct7)[0]["P2"]["c"]) for s in (1, 2, 3))
    assert differs
    r, _ = shuffled(0, rec, struct, m_mode="recompute")
    ph = rec["phases"]["P2"]
    for j, i in enumerate(event_idx(ph)):
        region = struct["P2"][i][1]
        assert abs(float(r["P2"]["m"][j]) - float(r["P2"]["p"][i, region].float().sum())) < 3e-3


def test_t_shuffle_restricted_donors():
    rec, struct = synth_record(8, n_p2=6, n_p2c=8)
    for max_drop in (0.0, 0.10, 1.0):
        out, stats = shuffled(0, rec, struct, donors="restricted", max_drop=max_drop)
        for phase, ph in rec["phases"].items():
            ev = event_idx(ph); new = out[phase]
            for kind, perm in stats[phase]["perm"].items():
                js = [j for j, i in enumerate(ev) if ph["rows"][i][1] == kind]
                drop = BT.donor_drop_matrix(ph["p"].float()[[ev[j] for j in js]], [struct[phase][ev[j]][0] for j in js], B)
                for a, b in enumerate(perm):
                    assert b != a                                                          # never its own target
                    assert float(new["c"][js[a]]) == float(ph["c"][js[b]]) and float(new["m"][js[a]]) == float(ph["m"][js[b]])
                    others = [x for x in range(len(js)) if x != a]
                    if any(float(drop[a, x]) <= max_drop for x in others):
                        assert float(drop[a, b]) <= max_drop + 1e-6                        # an admissible donor
                    else:                                                                   # fallback: the least-dropping other row
                        assert float(drop[a, b]) == min(float(drop[a, x]) for x in others)
                    _, dropped = BT.carry_row(ph["p"][ev[js[b]]], struct[phase][ev[js[a]]][0])
                    assert abs(dropped - float(drop[a, b])) < 1e-4                         # the matrix is carry_row's drop
            loc = [i for i, r in enumerate(ph["rows"]) if r[1] == "locus"]
            assert torch.equal(new["p"][loc], ph["p"][loc])
        if max_drop == 1.0:
            assert all(st["fallback"] == 0 for st in stats.values())
    a, _ = shuffled(3, rec, struct, donors="restricted"); b, _ = shuffled(3, rec, struct, donors="restricted")
    assert all(torch.equal(a[ph]["p"], b[ph]["p"]) for ph in a)                            # a function of the seed
    with pytest.raises(ValueError):
        shuffled(0, rec, struct, donors="nope")


def test_restricted_donors_rule():
    drop = torch.tensor([[0.0, 0.5, 0.05], [0.3, 0.0, 0.2], [0.01, 0.02, 0.0]])
    perm, n_fb = BT.restricted_donors(drop, random.Random(0), 0.10)
    assert perm[0] == 2 and perm[1] == 2 and n_fb == 1 and perm[2] in (0, 1)              # row 1: fallback to its least drop


def test_carry_row_drops_unreachable_mass():
    p = torch.tensor([0.5, 0.25, 0.25, 0.0])
    q, dropped = BT.carry_row(p, [0, 2])
    assert torch.allclose(q, torch.tensor([2 / 3, 0, 1 / 3, 0])) and abs(dropped - 0.25) < 1e-6
    q, dropped = BT.carry_row(p, [3])
    assert torch.allclose(q, torch.tensor([0, 0, 0, 1.0])) and dropped == 1.0


# ------------------------------------------------------------------ T-const
CC = {"P1": 0.7, "P2": 1.2, "P2C": 1.6}


def synth_counts(struct, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for phase, rows in struct.items():
        cnt = torch.zeros(len(rows), B)
        for i, (reach, _) in enumerate(rows):
            cnt[i, reach] = torch.randint(1, 30, (len(reach),), generator=g).float()
        out[phase] = cnt
    return out


def test_t_const_length_spread_region_mass_and_constant_c():
    rec, struct = synth_record(9)
    counts = synth_counts(struct, 9)
    for phase, ph in rec["phases"].items():
        new = BT.t_const_phase(ph, struct[phase], counts[phase], MASS, CC)
        assert new["p"].shape == ph["p"].shape and new["p"].dtype == torch.float16
        assert new["m"].shape == ph["m"].shape and new["c"].shape == ph["c"].shape
        assert new["rows"] == ph["rows"] and new["keys"] == ph["keys"]
        p = new["p"].float()
        for i, (r, (reach, region)) in enumerate(zip(ph["rows"], struct[phase])):
            assert float(p[i, [b for b in range(B) if b not in reach]].abs().sum()) == 0.0
            mass = MASS["P1" if r[1] == "locus" else r[1]]
            assert abs(float(p[i, region].sum()) - mass) < 2e-3                          # window rows too
            for part, tot in ((region, mass), ([b for b in reach if b not in region], 1 - mass)):
                want = counts[phase][i, part] / counts[phase][i, part].sum() * tot
                assert torch.allclose(p[i, part], want, atol=2e-3)                       # in proportion to the key counts
        for j, i in enumerate(event_idx(ph)):
            assert float(new["c"][j]) == pytest.approx(CC[ph["rows"][i][1]])             # one constant per pool
            assert abs(float(new["m"][j]) - MASS[ph["rows"][i][1]]) < 1e-6
    assert torch.allclose(BT.length_row(torch.tensor([2.0, 6.0, 0, 0]), [], 0.4), torch.tensor([0.25, 0.75, 0, 0]))
    assert torch.allclose(BT.length_row(torch.tensor([0, 1.0, 3.0, 0]), [1, 2], 0.4), torch.tensor([0, 0.25, 0.75, 0]))
    with pytest.raises(ValueError):
        BT.length_row(torch.zeros(4), [1], 0.4)


def test_row_key_counts_support_is_the_reach():
    offsets = [(2 * t, 2 * t + 2) for t in range(20)]
    base_tb = torch.tensor([1 + t // 5 for t in range(20)])
    p1 = M.MechEvent("P1", "A01", 0, 0, 30, spans={"region": [(10, 20)]})
    p2 = M.MechEvent("P2", "A01.1", 0, 4, 36, spans={"self_line": [(10, 14)], "S": [(20, 24)], "prefix": [(30, 34)]})
    rows = {"P1": [(14, "locus", 0, -1), (15, "P1", 0, 0)], "P2": [(17, "P2", 1, 0), (12, "P2", 1, 0)]}
    st = BT.row_structure(base_tb, offsets, [p1, p2], rows, n_base=5)
    cnt = BT.row_key_counts(base_tb, offsets, [p1, p2], rows, 5, {"P1": 5, "P2": 5 + len(M.EVENT_BUCKETS)})
    for phase in rows:
        for i, (reach, _) in enumerate(st[phase]):
            assert torch.nonzero(cnt[phase][i]).flatten().tolist() == reach
            assert float(cnt[phase][i].sum()) == rows[phase][i][0] + 1                  # every key 0..pos counted once
    assert cnt["P1"][1].tolist()[:5] == [0, 5, 5, 5, 1]


def test_ranked_c_medians(tmp_path):
    for s in range(3):
        torch.save(synth_record(s)[0], tmp_path / f"n{s}.mech.pt")
    med = BT.ranked_c_medians(sorted(tmp_path.glob("*.mech.pt")))
    allc = {k: [] for k in BT.EVENT_KINDS}
    for s in range(3):
        rec, _ = synth_record(s)
        for ph in rec["phases"].values():
            for j, i in enumerate(event_idx(ph)):
                allc[ph["rows"][i][1]].append(float(ph["c"][j]))
    for k in BT.EVENT_KINDS:
        t = torch.tensor(allc[k], dtype=torch.float64)
        assert abs(med[k] - float(t.median())) < 1e-12 and abs(med[f"abs_{k}"] - float(t.abs().median())) < 1e-12


# ------------------------------------------------------------------ teacher-side pools
def ranked_pools(n_heads=16):
    def pool(layers, n=40):
        heads = [f"L{l}H{h}" for l in layers for h in range(n_heads)][: n * 3: 3][:n]
        w = [2.0 ** -(i / 4) for i in range(len(heads))]; t = sum(w)
        return {h: x / t for h, x in zip(heads, w)}
    return {"P1": pool(range(20, 36)), "P2": pool(range(14, 36)), "P2C": pool(range(18, 36)), "locus": pool(range(10, 22))}


def test_t_equal_pools():
    raw = ranked_pools(); out = BT.t_equal_pools(raw)
    for kind in BT.EVENT_KINDS:
        assert set(out[kind]) == set(raw[kind]) and len(set(out[kind].values())) == 1
        assert abs(sum(out[kind].values()) - 1) < 1e-12
    assert out["locus"] == raw["locus"]


def test_t_attn_pools_and_ranking():
    raw = ranked_pools(); nl, nh = 36, 16
    g = torch.Generator().manual_seed(0)
    sums = {k: torch.rand(nl, nh, generator=g, dtype=torch.float64) * 10 for k in BT.EVENT_KINDS}
    sums["P2"][3, 4] = sums["P2"][5, 1] = 1e3                      # a tie: broken by layer
    counts = {k: 10 for k in BT.EVENT_KINDS}
    rk = BT.ranking_from_sums(sums, counts, nl, nh)
    assert rk["P2"][:2] == ["L3H4", "L5H1"]
    for k in BT.EVENT_KINDS:
        mean = [float(sums[k][M.parse_head(h)[0], M.parse_head(h)[1]]) for h in rk[k]]
        assert mean == sorted(mean, reverse=True) and len(set(rk[k])) == nl * nh
    out = BT.t_attn_pools(raw, rk)
    for kind in BT.EVENT_KINDS:
        assert list(out[kind]) == rk[kind][:40]
        assert list(out[kind].values()) == sorted(raw[kind].values(), reverse=True)        # the ranked profile, best head heaviest
    assert out["locus"] == raw["locus"]
    with pytest.raises(ValueError):
        BT.t_attn_pools(raw, {k: v[:10] for k, v in rk.items()})


def test_head_region_mass():
    att = torch.softmax(torch.randn(3, 2, 6), -1)
    km = torch.tensor([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1]], dtype=torch.bool)
    mass = BT.head_region_mass(att, km)
    assert torch.allclose(mass[:, 0], att[:, 0, :2].sum(-1)) and torch.allclose(mass[:, 1], att[:, 1, [3, 5]].sum(-1))


def test_rank_merge(tmp_path):
    nl, nh = 4, 3
    parts = []
    for i in range(2):
        s = {k: (torch.arange(nl * nh, dtype=torch.float64).view(nl, nh) * (i + 1) * (1 if k != "P1" else -1)).tolist() for k in BT.EVENT_KINDS}
        f = tmp_path / f"part_{i}.json"
        f.write_text(json.dumps({"notes": 2, "counts": {k: 5 for k in BT.EVENT_KINDS}, "n_layers": nl, "n_heads": nh, "layers": list(range(nl)),
                                 "ranked": "r", "shard": f"{i}/2", "limit_notes": 0, "sums": s}))
        parts.append(str(f))
    out = tmp_path / "rk.json"
    assert TP.main(["rank-merge", "--parts", *parts, "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["ranking"]["P2"][0] == "L3H2" and r["ranking"]["P1"][0] == "L0H0" and r["counts"]["P2C"] == 10
    assert abs(r["mean_region_mass"]["P2"][3][2] - 11 * 3 / 10) < 1e-12
    assert TP.main(["rank-merge", "--parts", parts[0], "--out", str(out)]) == 1               # an incomplete shard set


# ------------------------------------------------------------------ RandHeads-L
def head_sets(nl, nh, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for kind in ("P1", "P2", "P2C"):
        I = torch.rand(nl * nh, generator=g).tolist()
        order = sorted(range(nl * nh), key=lambda j: -I[j])
        out[kind] = {"ranking_contrast": [f"L{j // nh}H{j % nh}" for j in order], "I_contrast": I}
    return out


def test_randheads_l_layers_subset_profile_no_overlap():
    raw = ranked_pools(n_heads=16)
    sets = head_sets(36, 16)
    for mode in BT.LM_MODES:
        for seed in (0, 1):
            lm = {k: BT.resample_pool_t(w, sets, k, mode, seed, 36, 16) for k, w in raw.items()}
            assert BT.check_lm_pool(raw, lm, 36, 16, mode) == []
            for k, w in raw.items():
                assert {M.parse_head(h)[0] for h in lm[k]} <= {M.parse_head(h)[0] for h in w}
    a = {k: BT.resample_pool_t(w, sets, k, "layers_hist", 0, 36, 16) for k, w in raw.items()}
    b = {k: BT.resample_pool_t(w, sets, k, "layers_hist", 0, 36, 16) for k, w in raw.items()}
    c = {k: BT.resample_pool_t(w, sets, k, "layers_hist", 1, 36, 16) for k, w in raw.items()}
    assert a == b and a != c and set(a["P1"]) != set(a["locus"])


def test_randheads_l_full_layer_is_refused():
    w = {f"L3H{h}": 1 / 4 for h in range(4)}
    with pytest.raises(ValueError):
        BT.resample_pool_t(w, {}, "P1", "layers_hist", 0, 8, 4)
    with pytest.raises(ValueError):
        BT.resample_pool_t(w, {}, "P1", "layers", 0, 8, 4)


def test_old_resample_modes_are_unchanged():
    raw = ranked_pools(n_heads=16); sets = head_sets(36, 16, seed=3)
    for mode in ("random", "bottom", "uniform"):
        for seed in (0, 1, 7):
            for k, w in raw.items():
                assert BT.resample_pool_t(w, sets, k, mode, seed, 36, 16) == M.resample_pool(w, sets, k, mode, seed, 36, 16, locus_kind="locus")
    # and the draw is the frozen one: random.Random(seed * 104729 + kind offset).sample over the kind's ranking
    w = raw["P2C"]
    rng = random.Random(7 * 104729 + 3)
    assert list(BT.resample_pool_t(w, sets, "P2C", "random", 7, 36, 16)) == rng.sample(sets["P2C"]["ranking_contrast"], len(w))


def test_lm_pool_cli_writes_a_trainer_pool_file(tmp_path):
    pytest.importorskip("transformers")
    from train_student import pools_equal, student_pools
    nl, nh = 12, 8
    hs = tmp_path / "head_sets_contrast.json"; hs.write_text(json.dumps(head_sets(nl, nh, seed=5)))
    mc = tmp_path / "config.json"; mc.write_text(json.dumps({"num_hidden_layers": nl, "num_attention_heads": nh}))
    out = tmp_path / "pools" / "lm0.json"
    assert BT.main(["lm-pool", "--head-sets", str(hs), "--model-config", str(mc), "--pool-seed", "0", "--lm-mode", "layers", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    ranked = student_pools(str(hs), "", 40, 1.0, "hd", 0, nl, nh, log=lambda m: None)
    assert set(d["pools"]) == set(ranked) and pools_equal(d["meta"]["ranked_pools"], ranked)
    assert BT.check_lm_pool(ranked, d["pools"], nl, nh, "layers") == []
    assert not pools_equal(d["pools"], ranked)
    assert BT.main(["lm-pool", "--head-sets", str(hs), "--model-config", str(mc), "--out", str(out)]) == 2      # never redrawn


# ------------------------------------------------------------------ the divergence guard and finish
def write_set(d, recs):
    d.mkdir(parents=True, exist_ok=True)
    for name, r in recs.items():
        torch.save(r, d / f"{name}.mech.pt")
    (d / "mech_config.json").write_text(json.dumps({"k": 40, "window": 3, "model": "teacher"}))


def test_guard_wiring_and_finish(tmp_path):
    recs = {f"n{s}": synth_record(s) for s in range(3)}
    ranked = tmp_path / "ranked"; write_set(ranked, {n: r for n, (r, _) in recs.items()})
    even = tmp_path / "even"
    write_set(even, {n: {**r, "phases": {ph: BT.t_even_phase(v, st[ph], MASS) for ph, v in r["phases"].items()}} for n, (r, st) in recs.items()})
    out = tmp_path / "div_even.json"
    assert BT.main(["guard", "--ranked", str(ranked), "--control", str(even), "--variant", "even", "--out", str(out), "--require-notes", "3"]) == 0
    res = json.loads(out.read_text())
    assert res["dt012_t_guard"]["verdict"] == "PASS" and res["counts"]["notes"] == 3
    same = tmp_path / "same"; write_set(same, {n: r for n, (r, _) in recs.items()})
    assert BT.main(["guard", "--ranked", str(ranked), "--control", str(same), "--variant", "shuffle", "--out", str(tmp_path / "d2.json")]) == 1
    assert json.loads((tmp_path / "d2.json").read_text())["dt012_t_guard"]["verdict"] == "FAIL"
    assert BT.main(["guard", "--ranked", str(ranked), "--control", str(same), "--variant", "equal", "--out", str(tmp_path / "d3.json")]) == 0
    assert json.loads((tmp_path / "d3.json").read_text())["dt012_t_guard"]["verdict"] == "REPORTED"
    # finish: refuses a partial set, then writes mech_config.json carrying the ranked set's + the variant's parameters
    part = tmp_path / "part"; part.mkdir()
    torch.save(recs["n0"][0], part / "n0.mech.pt")
    (part / "t_params.json").write_text(json.dumps({"variant": "even", "mass_by_pool": MASS}))
    assert BT.main(["finish", "--ranked", str(ranked), "--out", str(part)]) == 1
    for n in ("n1", "n2"):
        torch.save(recs[n][0], part / f"{n}.mech.pt")
    assert BT.main(["finish", "--ranked", str(ranked), "--out", str(part)]) == 0
    cfg = json.loads((part / "mech_config.json").read_text())
    assert cfg["window"] == 3 and cfg["dt012_t"]["variant"] == "even" and cfg["built_from"] == str(ranked)


def test_guard_verdict_rule():
    res = {"pools": {"P2": {"kl_q25_med_q75": [0, 0.04, 0]}, "P2C": {"kl_q25_med_q75": [0, 0.2, 0]}}, "barely_differs": False, "kl_floor": 0.05}
    assert BT.guard_verdict(res, "attn")["verdict"] == "FAIL"           # one kind below the floor: not a pass (stricter than DT-009)
    ok = {**res, "pools": {"P2": {"kl_q25_med_q75": [0, 0.05, 0]}, "P2C": {"kl_q25_med_q75": [0, 0.2, 0]}}}
    assert BT.guard_verdict(ok, "attn")["verdict"] == "PASS"
    assert BT.guard_verdict({**res, "barely_differs": True}, "attn")["verdict"] == "FAIL"
    assert BT.guard_verdict({**res, "barely_differs": True}, "equal")["verdict"] == "REPORTED"
    assert BT.guard_verdict({**res, "barely_differs": None}, "even")["verdict"] == "NOT READ"
    assert BT.guard_verdict(ok, "const")["verdict"] == "PASS" and BT.guard_verdict(res, "const")["verdict"] == "FAIL"


def test_rank_note_matches_eager_attention():
    """t_teacher_pass.rank_note (captured Q/K, rows recomputed) against output_attentions of an eager forward pass, on a
    tiny random Qwen3 (GQA: 4 heads, 2 KV heads)."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3Config"):
        pytest.skip("no Qwen3 in this transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    cfg._attn_implementation = "sdpa"
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (40,)).tolist()
    rows = [(12, "P2", 0), (30, "P2C", 1), (35, "P1", 2), (36, "P2", 0)]
    tb = torch.randint(0, 6, (40,))
    maps = {0: (tb, [1, 2]), 1: (tb, [3]), 2: (tb, [])}
    sums, counts = TP.rank_note(model, [0, 1], ids, rows, maps, 4, 2)
    assert counts == {"P1": 1, "P2": 2, "P2C": 1}
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        att = model(torch.tensor([ids]), output_attentions=True).attentions          # per layer (1, H, S, S)
    for kind in BT.EVENT_KINDS:
        want = torch.zeros(2, 4, dtype=torch.float64)
        for pos, k, ev in rows:
            if k != kind:
                continue
            mask = torch.isin(tb, torch.tensor(maps[ev][1], dtype=torch.long))
            for layer in range(2):
                want[layer] += att[layer][0, :, pos, mask].sum(-1).double()
        assert torch.allclose(sums[kind], want, atol=1e-5), kind
