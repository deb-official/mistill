"""Random-draw provenance for ef_intervene_generate.py (DT-004 B0; PLAN/DT-004-GENERALITY.md §5.5 defect 1, E16).

Protocol 1 (DT-003 A1: every HF output written before 2026-10-23). The draw seed was
    int.from_bytes(f"{name}:{kind}:{d}".encode()[-8:], "little")
-- the LAST eight bytes of the key. For every set name and the single-digit draws used, those bytes are
b'dheads:0' (randheads) / b'ndsets:0' (randsets): the seed did not depend on the set name as the docstring said,
so the RNG stream was identical for every set. The drawn heads still differed whenever the head lists differed
(matched_random draws, per head of S, among the heads of that layer not in S), so no two sets of different
composition received identical draws; but the streams were not independent across sets. Within-set comparisons
(target vs sham vs randheads on the same set) are unaffected: each is a valid layer / count-matched draw.

Protocol 2 (from 2026-10-23). The seed is the first eight bytes of sha256 over the FULL key, so every
(set, kind, draw) has its own stream. Outputs written under protocol 1 are kept as they are: a selection.json /
config.json without a `draw_protocol` field IS protocol 1, and resuming into such a directory under protocol 2 is
refused (check_resume) -- new draws go to new directories. A reread of old outputs estimates the old intervention;
updated random-control effects need new generation.
"""
import hashlib, json
from pathlib import Path

import numpy as np

LEGACY, CURRENT = 1, 2


def draw_seed(name, kind, d, protocol=CURRENT):
    key = f"{name}:{kind}:{d}".encode()
    if protocol == LEGACY:
        return int.from_bytes(key[-8:], "little")
    if protocol == CURRENT:
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    raise ValueError(f"unknown draw protocol {protocol}")


def matched_random(heads, n_heads, rng):
    """Layer / count-matched random heads: for each (l, h) in `heads` a different head of layer l, not in `heads`,
    distinct within the draw."""
    taken = set(heads)
    out = []
    for l, h in heads:
        free = [x for x in range(n_heads) if (l, x) not in taken]
        pick = int(rng.choice(free))
        taken.add((l, pick)); out.append((l, pick))
    return out


def lab(lh):
    return f"L{lh[0]}H{lh[1]}"


def build_draws(sets, n_heads, random_draws, protocol=CURRENT):
    """sets: [(name, [(l, h)], source)] -> (draws {(name, kind, d): [(l, h)]}, record {name: {heads, source, randheads,
    randsets}}) -- the record is selection.json's `sets` entry, byte-compatible with the protocol-1 layout."""
    draws, rec = {}, {}
    for name, heads, src in sets:
        rec[name] = {"heads": [lab(h) for h in heads], "source": src, "randheads": [], "randsets": []}
        for d in range(random_draws):
            for kind in ("randheads", "randsets"):
                rng = np.random.default_rng(draw_seed(name, kind, d, protocol))
                draws[(name, kind, d)] = matched_random(heads, n_heads, rng)
                rec[name][kind].append([lab(h) for h in draws[(name, kind, d)]])
    return draws, rec


def config_key(args_or_cfg, protocol=None):
    """The fields that fix what a generation under this directory MEANS (host paths, shards, caches, wall budgets and
    the intervention list are deliberately absent: pass 2 extended pass 1's intervention list in place)."""
    g = (lambda k, dflt=None: args_or_cfg.get(k, dflt)) if isinstance(args_or_cfg, dict) else (lambda k, dflt=None: getattr(args_or_cfg, k, dflt))
    dec = g("decoding") or {"temperature": g("temperature"), "top_p": g("top_p"), "top_k": g("top_k"), "max_new_tokens": g("max_new_tokens"),
                            "seed_base": g("seed_base"), "seed_rule": "seed_base + 1000 * case_index + sample"}
    conds = g("conds"); conds = [c for c in conds.split(",") if c] if isinstance(conds, str) else list(conds)
    return {"model": Path(str(g("model"))).name, "yarn_factor": float(g("yarn_factor")), "regime": g("regime", "decode"), "conds": conds,
            "n_samples": int(g("n_samples")), "decoding": dec, "draw_protocol": int(protocol if protocol is not None else g("draw_protocol", LEGACY))}


def selection_hash(sets_record, key):
    return hashlib.sha256(json.dumps({"sets": sets_record, "key": key}, sort_keys=True).encode()).hexdigest()


class ResumeMismatch(RuntimeError):
    pass


def check_resume(out, sets_record, key):
    """Refuse to resume into `out` when its stored selection.json / config.json describe a different frozen
    configuration: a protocol-1 directory under protocol 2, a set whose heads or draws differ, or a changed decoding
    / sample / condition key. Extensions are allowed (new set names; more draws whose stored prefix matches), because
    that is how pass 2 was added to pass 1. Returns a list of notes (empty = fresh directory)."""
    out = Path(out); notes = []
    sel_p, cfg_p = out / "selection.json", out / "config.json"
    if not sel_p.exists() and not cfg_p.exists():
        return notes
    problems = []
    if cfg_p.exists():
        try:
            stored = json.loads(cfg_p.read_text())
        except Exception as e:                                     # noqa: BLE001
            raise ResumeMismatch(f"{cfg_p}: unreadable ({e})")
        sk = config_key(stored)
        for f in sk:
            if json.dumps(sk[f], sort_keys=True) != json.dumps(key[f], sort_keys=True):
                problems.append(f"config.{f}: stored {sk[f]!r} vs this run {key[f]!r}")
        notes.append(f"stored draw_protocol {sk['draw_protocol']}")
    if sel_p.exists():
        try:
            ssets = json.loads(sel_p.read_text()).get("sets", {})
        except Exception as e:                                     # noqa: BLE001
            raise ResumeMismatch(f"{sel_p}: unreadable ({e})")
        for name, s in ssets.items():
            if name not in sets_record:
                notes.append(f"stored set {name} not in this run (kept as is)"); continue
            n = sets_record[name]
            if s.get("heads") != n["heads"]:
                problems.append(f"set {name}: heads differ ({len(s.get('heads', []))} stored vs {len(n['heads'])})")
            for kind in ("randheads", "randsets"):
                a, b = s.get(kind, []), n[kind]
                if len(a) > len(b) or a != b[: len(a)]:
                    problems.append(f"set {name}: {kind} draws differ from the stored ones (draw protocol or head list changed)")
        for name in sets_record:
            if name not in ssets:
                notes.append(f"new set {name} (extension)")
    if problems:
        raise ResumeMismatch(f"refusing to resume into {out}: the stored frozen configuration differs --\n  " + "\n  ".join(problems)
                             + "\n  (protocol-1 outputs stay in their own directories; start new draws in a NEW --out)")
    return notes
