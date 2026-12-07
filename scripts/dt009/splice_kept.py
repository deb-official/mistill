#!/usr/bin/env python3
"""DT-009 amendment 1: make the parts of a control target set that the control KEEPS bitwise equal to MISTILL's.

A control pass recomputes everything in one teacher forward pass, on whatever GPU it runs on. The parts the control is
meant to keep (the window rows' p, read through the locus pool; and, in the attention scope, m and c, read through the
ranked pools) then differ from the stored DT-001 targets by the forward pass's cross-hardware noise. This script copies
those parts from the stored set, so that a control differs from MISTILL's targets in the replaced parts only.

  --scope full   window rows' p  <- stored            (event rows' p, m, c stay the control's)
  --scope attn   window rows' p, m, c  <- stored      (event rows' p stays the control's)

Writes a new directory; never edits its input. Refuses a note whose row layout differs from the stored one.

  python scripts/dt009/splice_kept.py --control $A/DT-009/targets_mech_dtk_tuni_attn --stored $A/DT-001/targets_mech_dtk \\
      --scope attn --out $A/DT-009/targets_mech_dtk_tuni_attn_sp
"""
import argparse, glob, json, os, sys
from pathlib import Path

import torch

KEPT_POOLS_EXCLUDED = ("P1", "P2", "P2C")     # the pools a control replaces (precompute_targets.CONTROL_KINDS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True); ap.add_argument("--stored", required=True)
    ap.add_argument("--scope", choices=["full", "attn"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true", help="tests only: splice a control set whose notes are a subset of the stored set")
    a = ap.parse_args()
    ids_c = {os.path.basename(f) for f in glob.glob(f"{a.control}/*.mech.pt")}
    ids_s = {os.path.basename(f) for f in glob.glob(f"{a.stored}/*.mech.pt")}
    if ids_c != ids_s and not (a.allow_partial and ids_c <= ids_s):
        print(f"FATAL: the control holds {len(ids_c)} notes and the stored set {len(ids_s)}; {len(ids_s - ids_c)} stored notes missing, "
              f"{len(ids_c - ids_s)} extra. A partial splice would train a student on fewer notes than MISTILL. Wait for the pass to finish.")
        return 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n = n_rows_kept = n_rows_ctl = 0
    for f in sorted(glob.glob(f"{a.control}/*.mech.pt")):
        ex = os.path.basename(f); fs = os.path.join(a.stored, ex)
        if not os.path.exists(fs):
            print(f"FATAL: {ex} is not in the stored set"); return 1
        c = torch.load(f, weights_only=False, map_location="cpu"); s = torch.load(fs, weights_only=False, map_location="cpu")
        if set(c["phases"]) != set(s["phases"]) or c["n_base"] != s["n_base"]:
            print(f"FATAL: {ex}: phases or bucket axis differ from the stored set"); return 1
        for ph, sc in c["phases"].items():
            ss = s["phases"][ph]
            if list(sc["keys"]) != list(ss["keys"]) or sc["p"].shape != ss["p"].shape or len(sc["m"]) != len(ss["m"]):
                print(f"FATAL: {ex} {ph}: row layout differs from the stored set"); return 1
            kept = [i for i, row in enumerate(sc["rows"]) if row[1] not in KEPT_POOLS_EXCLUDED]
            p = sc["p"].clone()
            if kept:
                p[kept] = ss["p"][kept].to(p.dtype)
            sc["p"] = p
            if a.scope == "attn":
                sc["m"] = ss["m"].clone(); sc["c"] = ss["c"].clone()
            n_rows_kept += len(kept); n_rows_ctl += len(sc["rows"]) - len(kept)
        torch.save(c, out / f"{ex}.tmp"); (out / f"{ex}.tmp").rename(out / ex)
        n += 1
    cfg = json.loads((Path(a.control) / "mech_config.json").read_text())
    cfg["spliced_from"] = {"stored": a.stored, "scope": a.scope,
                           "kept_from_stored": "window rows' p" + ("; m and c" if a.scope == "attn" else ""),
                           "notes": n, "rows_from_stored": n_rows_kept, "rows_from_control": n_rows_ctl}
    (out / "mech_config.json").write_text(json.dumps(cfg, indent=1))
    if not a.allow_partial and n != len(ids_s):
        print(f"FATAL: wrote {n} notes, expected {len(ids_s)}"); return 1
    print(f"{n} notes -> {out}: {n_rows_ctl} event rows keep the control's p, {n_rows_kept} window rows take the stored p"
          + ("; m and c taken from the stored set" if a.scope == "attn" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
