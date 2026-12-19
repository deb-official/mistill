#!/usr/bin/env python3
"""DT-014 config audit (PLAN/DT-014-R2-RUNS.md §B.1, §D.1; memory rule bf16-fp32-check-lambda): print each named run's
precision and lambda (and the other recipe keys) from its dumped config.json, so every compared arm's precision and lambda
come from configs, never from run names.

  python scripts/dt014/cfg_check.py <run dir> [<run dir> ...] [--json out.json]
"""
import json, sys
from pathlib import Path

KEYS = ("arm", "bf16_params", "lambda_p1", "lambda_p2", "terms", "write_norm", "heads", "k", "seed", "kl_mode", "yarn_factor",
        "thinking", "n_examples", "lr", "epochs", "global_batch", "target_key", "beta", "d2_beta", "mech_targets")


def row(d):
    d = Path(d)
    try:
        c = json.loads((d / "config.json").read_text())
    except Exception as e:  # noqa: BLE001
        return {"run": d.name, "error": str(e)}
    r = {"run": d.name}
    for k in KEYS:
        if k in c:
            v = c[k]
            r[k] = Path(v).name if k == "mech_targets" and v else v
    if "arm" not in c and "trl" in c:
        r["arm"] = "opd (TRL)"
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else ""
    if out:
        args = [a for a in args if a != out]
    rows = [row(a) for a in args]
    for r in rows:
        print(r["run"].ljust(46), " ".join(f"{k}={r[k]}" for k in KEYS if k in r), r.get("error", ""))
    if out:
        Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
