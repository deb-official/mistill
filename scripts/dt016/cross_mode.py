"""Argument guards and per-event head sets for DT-016's fixed-ranking knock-in copy."""
from __future__ import annotations

import numpy as np


def check_cross_args(args, bins: tuple[int, ...]) -> None:
    if not args.global_ki_only:
        return
    if not args.no_attr:
        raise SystemExit("--global-ki-only requires --no-attr")
    if tuple(bins) != (40,):
        raise SystemExit("--global-ki-only requires --bins 40")


def event_sets(Gk, bins, n_heads, rng, global_only, has_attr, local_kind):
    if global_only:
        return {k: {"global": Gk[:k]} for k in bins if k <= n_heads}
    return {
        k: {
            "global": Gk[:k],
            **({"local": local_kind[:k]} if has_attr else {}),
            "random": rng.choice(n_heads, size=k, replace=False),
            "bottom": Gk[-k:],
        }
        for k in bins if k <= n_heads
    }
