"""DT-004 locked statistics (memo B2 §1b §8): per-unit paired differences averaged over the seed pairs in which the unit is present, and a
95 % percentile bootstrap that resamples base-question GROUPS (all their units and all seed pairs together), 10,000 draws, seed 0."""
import numpy as np


def mean_over_pairs(diffs_by_pair):
    """[{unit: difference}] (one dict per seed pair) -> {unit: mean over the pairs in which the unit is present}."""
    acc = {}
    for d in diffs_by_pair:
        for u, x in d.items():
            acc.setdefault(u, []).append(float(x))
    return {u: float(np.mean(v)) for u, v in acc.items()}


def group_boot(values, group_of, draws=10000, seed=0):
    """values {unit: x}, group_of {unit: group} -> (mean over units, lo, hi, n_units, n_groups); each draw resamples groups with
    replacement and averages over every unit of the drawn groups (units weighted equally)."""
    units = sorted(values)
    groups = sorted({group_of[u] for u in units})
    members = {g: np.array([values[u] for u in units if group_of[u] == g], dtype=float) for g in groups}
    sums = np.array([members[g].sum() for g in groups]); cnts = np.array([len(members[g]) for g in groups], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(draws, len(groups)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.mean([values[u] for u in units])), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(units), len(groups)
