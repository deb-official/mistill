"""Where each arm's installed mechanism lives (DT-001 §7, walkthrough §5.8): the arm's own top-40 heads (HD-S on the
trained checkpoint) against the base student's top-40, Mech s0's top-40 and -- for the head-side ablations -- the heads
the objective actually supervised. Also prints what the base's top-40 and bottom-40 are made of: the attribution is
signed, so the bottom of the ranking is the most NEGATIVELY attributed heads, not inert ones.

  python scripts/head_overlap.py --artifacts ../artifacts --student SmolLM3-3B mech_bottom_t1__s0 mech_k8_t1__s0

The supervised set per phase is the trainer's (scripts/train_student.py): mech.head_pool at --k = the keys of the stored
weights[k] (else the top-k of the ranking, which is what its softmax is taken over); --heads bottom = the reversed base
ranking, first len(pool). No torch import (mech.py needs it; the CPU reader environment has none).
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

PHASES = ("P1", "P2", "P2C")
REFS = ("mech__s0", "mech__s1", "mech_randheads_t1__s0", "mech_randpos_t1__s0", "vanilla__s0", "vanilla__s1")


def head_sets(root: Path, name: str):
    f = root / f"HD-S-{name}" / "head_sets_contrast.json"
    return json.loads(f.read_text()) if f.exists() else None


def pool_keys(rec: dict, k: int) -> list:
    stored = rec.get("weights", {}).get(str(k))
    return list(dict(stored["w"])) if stored else rec["ranking_contrast"][:k]


def importances(rec: dict) -> list:
    I = rec["I_contrast"]
    return sorted(I.values() if isinstance(I, dict) else I, reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--student", required=True, help="Qwen3-4B or SmolLM3-3B; the base's head sets are HD-S-<student>/")
    ap.add_argument("arms", nargs="*", help="arm suffixes after '<student>__' to read (the head-side ablations)")
    args = ap.parse_args()
    root, st = Path(args.artifacts), args.student
    base = head_sets(root, st)
    if base is None:
        raise SystemExit(f"no HD-S-{st}/head_sets_contrast.json under {root}")

    print(f"## what the base's pools are made of ({st}; signed attribution I_contrast)")
    for kd in PHASES:
        I = importances(base[kd]); n = len(I); top, bot = I[:40], I[-40:]
        print(f"  {kd:3s} {n} heads | top-40 {top[0]:+.3f} .. {top[-1]:+.3f} (sum {sum(top):+.2f}) | bottom-40 "
              f"{bot[0]:+.3f} .. {bot[-1]:+.3f} (sum {sum(bot):+.2f}) | negative {sum(1 for x in I if x < 0)} | "
              f"median {I[n // 2]:+.4f}")

    mech = head_sets(root, f"{st}__mech__s0")
    for kd in PHASES:
        br = base[kd]["ranking_contrast"]; pos = {h: i for i, h in enumerate(br)}; base40 = set(br[:40])
        m40 = set(mech[kd]["ranking_contrast"][:40]) if mech else set()
        print(f"## {kd}: own top-40 shared with the base's top-40 | with Mech s0's top-40"
              f" | supervised heads in the arm's own top-40 / top-8 | own top-8 at base ranks")
        for arm in list(REFS) + list(args.arms):
            hs = head_sets(root, f"{st}__{arm}")
            if hs is None:
                if arm in args.arms:
                    print(f"  {arm:28s} no HD-S")
                continue
            own = hs[kd]["ranking_contrast"]
            line = f"  {arm:28s} {len(set(own[:40]) & base40):2d} | {len(set(own[:40]) & m40):2d}"
            m = re.search(r"_k(\d+)_", arm)
            if "bottom" in arm or m:
                k = int(m.group(1)) if m else 40
                pool = pool_keys(base[kd], k)
                sup = set(list(reversed(br))[:len(pool)]) if "bottom" in arm else set(pool)
                line += (f" | {len(sup)} supervised: {len(set(own[:40]) & sup)} in own top-40, "
                         f"{len(set(own[:8]) & sup)} in own top-8 | {[pos.get(h) for h in own[:8]]}")
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
