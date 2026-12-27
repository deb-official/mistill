from scripts.dt017 import read_crossfit as R


def test_collapse_and_bootstrap_use_patient_units():
    key = ("P1", 8, "global")
    notes = {
        "mimic_000_nodx": {key: {"ki": 0.2}},
        "mimic_000_full": {key: {"ki": 0.4}},
        "mimic_001_nodx": {key: {"ki": 0.8}},
    }
    collapsed = R.collapse(notes)
    assert len(collapsed) == 2
    assert collapsed["mimic_000"][key]["ki"] == 0.30000000000000004
    ci = R.boot_ci(collapsed, "P1", 8, "global", "ki", n_boot=100, seed=0)
    assert ci["notes"] == 2 and abs(ci["mean"] - 0.55) < 1e-12
    assert ci["median"] == 0.55


def test_cells_use_ki_prefixed_configs_for_knockin_stats():
    notes = {
        "patient": {
            ("P1", 8, "ki_global_tn"): {"ki": 0.5, "raw_ki": 2.0, "range": 4.0},
            ("P1", 8, "ki_lmrandom_tn_0"): {"ki": 0.1, "raw_ki": 0.5, "range": 4.0},
            ("P1", 8, "nec_all_global_tn"): {"nec_floor": 0.2, "ros": 0.1, "flips": 0.0, "nec_raw": 0.2, "raw_nec": 3.0},
            ("P1", 8, "nec_all_lmrandom_tn_0"): {"nec_floor": 0.05, "ros": 0.02, "flips": 0.0, "nec_raw": 0.05, "raw_nec": 0.5},
        }
    }
    out = R.cells(notes, n_boot=20, seed=0)
    assert out["P1|8|global_tn|nec_floor"]["median"] == 0.2
    assert out["P1|8|global_tn_vs_lmrandom_tn_0|nec_floor"]["wins"] == 1
    assert out["P1|8|global_tn|ki"]["median"] == 0.5
    assert out["P1|8|global_tn|raw_ki"]["median"] == 2.0
    assert out["P1|8|global_tn|range"]["median"] == 4.0
    assert out["P1|8|global_tn_vs_lmrandom_tn_0|ki"]["wins"] == 1
    verdict = R.reading({"A": out, "B": out, "pooled": out}, out)
    assert verdict["P1|8"]["per_fold_recovery"] == [0.5, 0.5]
    assert verdict["P1|8"]["reference_median"] == 0.5


def test_augment_adds_raw_margins_and_ranges():
    rows = [
        {"event": 0, "kind": "P1", "config": "clean", "margin": 4.0},
        {"event": 0, "kind": "P1", "config": "corr", "margin": -1.0},
        {"event": 0, "kind": "P1", "config": "all", "margin": 3.0},
        {"event": 0, "kind": "P1", "config": "nec_all_global", "k": 8, "margin": 1.0},
        {"event": 0, "kind": "P1", "config": "ki_global", "k": 8, "margin": 2.0},
    ]
    stats = R.augment(rows)
    key = ("P1", 8, "global")
    assert stats[("P1", 8, "nec_all_global")]["raw_nec"] == 3.0
    assert stats[("P1", 8, "ki_global")]["raw_ki"] == 3.0
    assert stats[("P1", 8, "ki_global")]["range"] == 4.0
    assert stats[("P1", 8, "ki_global")]["ki"] == 0.75
