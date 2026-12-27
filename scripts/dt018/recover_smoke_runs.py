#!/usr/bin/env python3
"""Recover DT-018 smoke run names after validating configuration metadata only."""
import argparse
import json
from pathlib import Path


def recover(root):
    root = Path(root)
    renamed = preserved = 0
    for dose in ("0.01", "0.03"):
        specifications = [("mech", "full", 0.0)]
        specifications += [("vanilla", "event_weight", weight) for weight in (1.5, 2, 3, 4, 6, 8)]
        for legacy, arm, weight in specifications:
            label = f"l{dose}_w{weight:g}__s0"
            source = root / f"SmolLM3-3B__dt018_smoke_{legacy}_{label}"
            target = root / f"SmolLM3-3B__dt018_smoke_{arm}_{label}"
            if source.exists():
                if target.exists():
                    raise ValueError(f"both legacy and corrected run directories exist for {arm} {dose} {weight}")
            elif target.exists():
                source = target
                preserved += 1
            else:
                raise FileNotFoundError(f"missing completed {arm} run for {dose} {weight}")
            config = json.loads((source / "config.json").read_text())
            done = json.loads((source / "done").read_text())
            if config["n_examples"] != 8 or done["steps"] != 1 or config["target_key"] != "nearmiss":
                raise ValueError(f"invalid smoke metadata for {arm} {dose} {weight}")
            if arm == "full" and config["terms"] != "attn,inter":
                raise ValueError(f"invalid full-arm terms for {dose}")
            if arm == "event_weight" and (config["arm"] != "vanilla" or config["event_weight"] != weight):
                raise ValueError(f"invalid event-weight metadata for {dose} {weight}")
            if source != target:
                source.rename(target)
                renamed += 1
    return {"renamed": renamed, "preserved": preserved, "runs_checked": renamed + preserved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    result = recover(args.runs)
    print(json.dumps({"RECOVERY_RUNS_OK": True, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
