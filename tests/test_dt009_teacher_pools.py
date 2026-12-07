"""DT-009: the teacher-side control pools (scripts/precompute_targets.control_pools)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from precompute_targets import CONTROL_KINDS, control_pools  # noqa: E402

N_HEADS = 40


def ranked():
    def pool(layers, n=40):
        heads = [f"L{l}H{h}" for l in layers for h in range(N_HEADS)][:n * 3:3][:n]
        w = [2.0 ** -i for i in range(len(heads))]; t = sum(w)
        return {h: x / t for h, x in zip(heads, w)}
    return {"P1": pool(range(24, 40)), "P2": pool(range(18, 40)), "P2C": pool(range(23, 40)), "locus": pool(range(15, 27))}


def layers_of(w):
    return {int(h[1:].split("H")[0]) for h in w}


def test_uniform_is_every_head_of_the_ranked_layers():
    raw = ranked(); out = control_pools(raw, "uniform", 0, N_HEADS)
    for kind in CONTROL_KINDS:
        assert layers_of(out[kind]) == layers_of(raw[kind])
        assert len(out[kind]) == len(layers_of(raw[kind])) * N_HEADS
        assert len(set(out[kind].values())) == 1 and abs(sum(out[kind].values()) - 1) < 1e-9
    assert out["locus"] == raw["locus"]


def test_random_keeps_the_profile_the_layers_and_excludes_the_ranked_heads():
    raw = ranked(); out = control_pools(raw, "random", 0, N_HEADS)
    for kind in CONTROL_KINDS:
        assert sorted(out[kind].values()) == sorted(raw[kind].values())
        assert layers_of(out[kind]) <= layers_of(raw[kind])
        assert not set(out[kind]) & set(raw[kind]) and len(out[kind]) == len(raw[kind])
    assert out["locus"] == raw["locus"]


def test_random_is_a_function_of_the_seed_and_the_kind():
    raw = ranked()
    a, b, c = (control_pools(raw, "random", s, N_HEADS) for s in (0, 0, 1))
    assert a == b and a["P2C"] != c["P2C"]
    same = dict(raw, P2=raw["P2C"])
    d = control_pools(same, "random", 0, N_HEADS)
    assert set(d["P2"]) != set(d["P2C"])          # the kind offset separates two pools drawn from one ranked pool


def test_the_input_is_not_modified():
    raw = ranked(); before = {k: dict(v) for k, v in raw.items()}
    control_pools(raw, "uniform", 0, N_HEADS); control_pools(raw, "random", 3, N_HEADS)
    assert raw == before
