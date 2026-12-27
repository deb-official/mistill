"""Full-identifier control streams for DT-017 (no suffix collisions)."""
from __future__ import annotations

import hashlib

import numpy as np


def control_rng(example_id: str, salt: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{example_id}|dt017|{salt}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))
