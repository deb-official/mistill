#!/usr/bin/env python3
"""DT-005 (record §6.5): the declared order and allocation of the BigCodeBench HELD-OUT pool, fixed 2026-10-27 before any held-out
output exists. The 200-task development carve has supplied b0 / b1 / b2 through usable position 180 (your §7.5), so the fresh A1
audit of bigcodebench_tci_r1 and the characterization confirmation draw from the held-out pool: its near-duplicate groups (split_v1)
shuffled with random.Random(20261028), each group contiguous, tasks within a group by number -- the split rule's own construction
with a new seed; tasks whose canonical solution does not pass both verification rounds are skipped, as render_bcb.py does for dev.
Allocation over the usable order: [0:32] development (the fresh audit, with dev usable [180:198]); [32:132] the programming
characterization confirmation; the rest reserved. Nothing outcome-dependent is used. Writes <bcb>/split_v1/heldout_order_v1.json.

  python -I heldout_order.py --bcb $D/data/bigcodebench --canonical $A/DT-005/code/canonical
"""
import argparse, json, random
from pathlib import Path

SEED, ALLOC = 20261028, (("dev_audit_r1", 0, 32), ("confirmation", 32, 132))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcb", required=True); ap.add_argument("--canonical", required=True)
    args = ap.parse_args()
    B, C = Path(args.bcb), Path(args.canonical)
    split = json.loads((B / "split_v1" / "split.json").read_text())
    groups = {}
    for t in split["heldout"]:
        groups.setdefault(split["group_of"][t], []).append(t)
    gids = sorted(groups)
    random.Random(SEED).shuffle(gids)
    order = [t for g in gids for t in sorted(groups[g], key=lambda x: int(x.split("/")[-1]))]
    ok = {}
    for r in ("r1", "r2"):
        for l in (C / f"results_{r}.jsonl").read_text().splitlines():
            if l.strip():
                j = json.loads(l); ok[j["task_id"]] = ok.get(j["task_id"], True) and j["status"] == "pass"
    usable = [t for t in order if ok.get(t, False)]
    alloc = {name: usable[a:b] for name, a, b in ALLOC}
    alloc["reserved"] = usable[ALLOC[-1][2]:]
    assert not set(order) & set(split["dev_order"]) and len(order) == split["n_heldout"]
    out = {"version": "heldout_order_v1", "seed": SEED, "fixed": "2026-10-27, before any held-out output (record §6.5)",
           "rule": "held-out groups shuffled with random.Random(20261028), each group contiguous, tasks within a group by number; "
                   "canonical non-passers (both verification rounds) skipped",
           "order": order, "excluded_canonical_nonpass": [t for t in order if not ok.get(t, False)], "usable": usable,
           "allocation": alloc, "allocation_slices": {name: [a, b] for name, a, b in ALLOC}}
    (B / "split_v1" / "heldout_order_v1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "allocation"}, indent=1))
    print({k: len(v) for k, v in alloc.items()})


if __name__ == "__main__":
    main()
