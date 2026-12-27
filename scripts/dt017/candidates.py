"""Deterministic exact-coverage candidates for DT-017 attribution passes."""
from __future__ import annotations

import numpy as np


def with_extra(candidates, n_heads: int, extra_random: int, seed: int) -> list[int]:
    base = list(dict.fromkeys(int(x) for x in candidates))
    if extra_random <= 0:
        return base
    outside = [j for j in range(n_heads) if j not in set(base)]
    if not outside:
        return base
    rng = np.random.default_rng(seed)
    extra = rng.choice(outside, size=min(extra_random, len(outside)), replace=False)
    return base + [int(j) for j in extra]
