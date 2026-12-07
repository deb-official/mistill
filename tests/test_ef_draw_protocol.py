"""Draw-protocol provenance for ef_intervene_generate.py (DT-004 B0, PLAN/DT-004-GENERALITY.md §5.5 defect 1, E16):

  1. protocol 1 reproduces the historical seeds (the last eight bytes of the key: identical for every set name) and
     the stored pilot draws (A1 pass 2, teacher, set `named` = L30H11 + L38H39 -> randheads L30H6 + L38H6, randsets
     L30H37 + L38H14; selection.json of REBUTTAL/A1/pilot_dev30_au2/hf/teacher, 40 heads per layer);
  2. protocol 2 seeds depend on the full key (set name, kind, draw) and are stable across processes (pinned values);
  3. the draws stay layer / count-matched, distinct and disjoint from the set under both protocols;
  4. resume rejection: a protocol-1 directory refuses a protocol-2 resume, a changed head list, a changed sample
     count / decoding / condition key; it accepts the same configuration, a new set name and more draws whose stored
     prefix matches; a directory without selection / config files is fresh.

Run: python tests/test_ef_draw_protocol.py   (or pytest; needs numpy only)
"""
import json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rebuttal"))
from ef_draws import LEGACY, CURRENT, ResumeMismatch, build_draws, check_resume, config_key, draw_seed, selection_hash  # noqa: E402

NAMED = [(30, 11), (38, 39)]
TOP = [(39, 29), (39, 10), (39, 12), (37, 6), (38, 24), (38, 22), (30, 11), (39, 25)]


def test_legacy_seeds_identical_across_sets():
    s = {n: draw_seed(n, "randheads", 0, LEGACY) for n in ("named", "top40", "top8", "anything")}
    assert len(set(s.values())) == 1 and s["named"] == int.from_bytes(b"dheads:0", "little")
    assert draw_seed("named", "randsets", 0, LEGACY) == int.from_bytes(b"ndsets:0", "little")
    assert draw_seed("named", "randheads", 1, LEGACY) != draw_seed("named", "randheads", 0, LEGACY)   # the draw index did reach the seed


def test_legacy_reproduces_stored_pilot_draws():
    _, rec = build_draws([("named", NAMED, {"named": "L30H11,L38H39"})], 40, 1, LEGACY)
    assert rec["named"]["randheads"][0] == ["L30H6", "L38H6"], rec["named"]["randheads"]
    assert rec["named"]["randsets"][0] == ["L30H37", "L38H14"], rec["named"]["randsets"]


def test_protocol2_full_key_and_pinned():
    assert draw_seed("named", "randheads", 0) == 14433180449398379173
    assert draw_seed("top40", "randheads", 0) == 13660133147406229817
    assert draw_seed("top8", "randheads", 0) == 14888583455484823056
    assert len({draw_seed(n, k, d) for n in ("named", "top40", "top8") for k in ("randheads", "randsets") for d in range(3)}) == 18
    _, r1 = build_draws([("named", NAMED, {}), ("top8", TOP, {})], 40, 2, CURRENT)
    _, r2 = build_draws([("named", NAMED, {}), ("top8", TOP, {})], 40, 2, CURRENT)
    assert r1 == r2 and r1["named"]["randheads"][0] != ["L30H6", "L38H6"]


def test_draws_matched_distinct_disjoint():
    for proto in (LEGACY, CURRENT):
        draws, _ = build_draws([("top8", TOP, {})], 40, 3, proto)
        for (name, kind, d), hs in draws.items():
            assert [l for l, _ in hs] == [l for l, _ in TOP]                    # layer-matched, same order and count
            assert len(set(hs)) == len(hs) and not (set(hs) & set(TOP))         # distinct, disjoint from S
            assert all(0 <= h < 40 for _, h in hs)


def _write(out, rec, key, protocol_field):
    cfg = {"model": "/x/models/Qwen3-14B", "yarn_factor": 4.0, "regime": "decode", "conds": ["original", "flipped"], "n_samples": 4,
           "decoding": key["decoding"], "interventions": ["clean", "sham", "target"], "random_draws": 1}
    if protocol_field is not None:
        cfg["draw_protocol"] = protocol_field
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "selection.json").write_text(json.dumps({"sets": rec, "cases": {}}))


def test_resume_rejection():
    args = {"model": "/y/elsewhere/Qwen3-14B", "yarn_factor": 4.0, "regime": "decode", "conds": "original,flipped", "n_samples": 4,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 16384, "seed_base": 0}
    key1, key2 = config_key(args, LEGACY), config_key(args, CURRENT)
    assert key1["model"] == "Qwen3-14B" and key1 != key2
    _, rec1 = build_draws([("named", NAMED, {})], 40, 1, LEGACY)
    _, rec2 = build_draws([("named", NAMED, {})], 40, 1, CURRENT)
    out = Path(tempfile.mkdtemp())
    assert check_resume(out, rec2, key2) == []                                 # fresh directory
    _write(out, rec1, key1, None)                                              # a historical directory: no draw_protocol field
    assert check_resume(out, rec1, key1)                                       # same configuration under protocol 1: allowed
    for bad_rec, bad_key, why in ((rec2, key2, "protocol 2 into a protocol-1 directory"),
                                  (build_draws([("named", [(30, 11), (38, 38)], {})], 40, 1, LEGACY)[1], key1, "changed heads"),
                                  (rec1, config_key({**args, "n_samples": 2}, LEGACY), "changed n_samples"),
                                  (rec1, config_key({**args, "max_new_tokens": 8192}, LEGACY), "changed decoding"),
                                  (rec1, config_key({**args, "conds": "original"}, LEGACY), "changed conditions"),
                                  (rec1, config_key({**args, "regime": "prefill"}, LEGACY), "changed regime")):
        try:
            check_resume(out, bad_rec, bad_key)
        except ResumeMismatch:
            pass
        else:
            raise AssertionError(f"resume accepted: {why}")
    # extensions: a new set name; more draws with a matching stored prefix
    _, ext = build_draws([("named", NAMED, {}), ("top8", TOP, {})], 40, 3, LEGACY)
    notes = check_resume(out, ext, key1)
    assert any("new set top8" in n for n in notes)
    # a protocol-2 directory accepts protocol 2 and refuses protocol 1
    out2 = Path(tempfile.mkdtemp()); _write(out2, rec2, key2, CURRENT)
    assert check_resume(out2, rec2, key2)
    try:
        check_resume(out2, rec1, key1)
    except ResumeMismatch:
        pass
    else:
        raise AssertionError("protocol 1 accepted into a protocol-2 directory")
    assert selection_hash(rec1, key1) != selection_hash(rec2, key2)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
