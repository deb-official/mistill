#!/usr/bin/env python3
"""DT-007 Stage F regression (PLAN/DT-007-EXPLAIN.md §7b): does the Stage F pass (mdace_evidence_heads_x.py) reproduce Stage E's stored
E-B2 output for an arm both can run (a Qwen3-4B arm: char events, a template that keeps the prompt)? Compares every input present in
both trees: the structure (n_prompt, T, event kinds / roles / codes / positions / token counts) must be equal, and the pooled masses
of every pool the two share are compared exactly and by the largest absolute difference. Numbers only.

  python scripts/dt007/f_regress.py --new $A/DT-007/F_regress/B2/base-Qwen3-4B/mdace --ref $A/DT-007/E/B2/base-Qwen3-4B/mdace
"""
import argparse, json, sys
from pathlib import Path


def compare(new_dir, ref_dir):
    new_dir, ref_dir = Path(new_dir), Path(ref_dir)
    files = sorted(f.name for f in new_dir.glob("md_*.json") if (ref_dir / f.name).exists())
    out = {"inputs": len(files), "structure_equal": 0, "events": 0, "mass_values": 0, "mass_exact": 0, "max_abs_diff": 0.0, "pools": set(), "bad": []}
    for name in files:
        a = json.loads((new_dir / name).read_text()); b = json.loads((ref_dir / name).read_text())
        keys = ("input", "doc", "mapping", "n_gold", "n_evidenced_codes", "n_prompt", "T", "n_events", "n_doc_tokens", "skipped")
        ok = all(a.get(k) == b.get(k) for k in keys) and len(a.get("events", [])) == len(b.get("events", []))
        for ea, eb in zip(a.get("events", []), b.get("events", [])):
            ok = ok and all(ea[k] == eb[k] for k in ("kind", "role", "code", "q", "n_pos", "n"))
            out["events"] += 1
            for pool in sorted(set(ea["mass"]) & set(eb["mass"])):
                out["pools"].add(pool)
                for cat, v in ea["mass"][pool].items():
                    d = abs(v - eb["mass"][pool][cat]); out["mass_values"] += 1; out["mass_exact"] += int(d == 0.0); out["max_abs_diff"] = max(out["max_abs_diff"], d)
        out["structure_equal"] += int(ok)
        if not ok:
            out["bad"].append(name)
    out["pools"] = sorted(out["pools"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--new", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--tol", type=float, default=1e-5)
    a = ap.parse_args(); r = compare(a.new, a.ref)
    print(json.dumps(r, indent=1))
    passed = r["inputs"] > 0 and r["structure_equal"] == r["inputs"] and r["max_abs_diff"] <= a.tol
    print("REGRESSION", "PASS" if passed else "FAIL", f"(inputs {r['inputs']}, structure equal {r['structure_equal']}, masses exact {r['mass_exact']} / {r['mass_values']}, max |diff| {r['max_abs_diff']:.2e}, tol {a.tol:g})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
