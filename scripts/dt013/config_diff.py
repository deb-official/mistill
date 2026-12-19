#!/usr/bin/env python3
"""DT-013 config-diff check (PLAN/DT-013-MCD.md §4; playbook rule 41): a cell's dumped config.json against its reference
cell's. Only the seed, the MCD flags and machine paths may differ; anything else is a refusal (exit 3) and is listed.

  python scripts/dt013/config_diff.py --ref <runs>/Qwen3-4B__vanilla_bf16__s0/config.json --run <out>/config.json

- MCD flags: every key starting with `mcd_`, the `dt013` block, `config_only`, `dry_run`.
- Machine paths: string values that are equal after the site root (`.../mistill/`) is cut off; `out` may differ wholly.
- Run metadata: `started`, `torch`, `seed` (and `pool_seed`, which follows the seed when unset), `stop_after` (the wall budget).
- Records added to train_student's config after the references ran (`pools`, `pool_source`, ...): derived, not recipe.
- A key present on one side only is allowed when its value there is the parser default (an option added after the
  reference ran, or one this trainer does not take), given in --defaults-from (train_student.py's parser by default).
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

META = {"started", "torch", "seed", "pool_seed", "out", "stop_after"}          # run metadata / the wall budget
DERIVED = {"pools", "pool_source", "pool_matches_draw", "pool_seed_effective"}  # records train_student added after the references ran
MCD_KEYS = {"dt013", "config_only", "dry_run"}
ROOT = re.compile(r"^.*?/mistill/")


def _strip(v):
    return ROOT.sub("<root>/", v) if isinstance(v, str) else v


def allowed_key(k):
    return k in META or k in DERIVED or k in MCD_KEYS or k.startswith("mcd_")


def diff(ref: dict, run: dict, defaults: dict | None = None) -> list[str]:
    """[violations]; empty = only allowed differences."""
    defaults = defaults or {}
    bad = []
    for k in sorted(set(ref) | set(run)):
        if allowed_key(k):
            continue
        if k not in run:
            if k in defaults and ref[k] == defaults[k]:
                continue
            bad.append(f"{k}: only in the reference ({ref[k]!r})"); continue
        if k not in ref:
            if k in defaults and run[k] == defaults[k]:
                continue
            bad.append(f"{k}: only in the run ({run[k]!r})"); continue
        a, b = ref[k], run[k]
        if a == b or _strip(a) == _strip(b):
            continue
        if isinstance(a, list) and isinstance(b, list) and [_strip(x) for x in a] == [_strip(x) for x in b]:
            continue
        bad.append(f"{k}: reference {a!r} != run {b!r}" if not (isinstance(a, list) and len(a) > 8) else
                   f"{k}: lists differ ({len(a)} vs {len(b)} items, {len(set(map(str, a)) ^ set(map(str, b)))} not shared)")
    return bad


def parser_defaults(script: str) -> dict:
    """The argparse defaults of a trainer script, read by running its entry point with parse_args intercepted (the
    parser is built, nothing else runs)."""
    import argparse as ap_mod, importlib.util
    sys.path.insert(0, str(Path(script).parent))
    spec = importlib.util.spec_from_file_location(f"_cfgdiff_{Path(script).stem}", script)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    got, orig = {}, ap_mod.ArgumentParser.parse_args

    class _Stop(Exception):
        pass

    def grab(self, args=None, namespace=None):
        req = [x for a in self._actions if a.required for x in (a.option_strings[0], "x")]
        got.update(vars(orig(self, req)))
        raise _Stop
    ap_mod.ArgumentParser.parse_args = grab
    try:
        m.parse([]) if hasattr(m, "parse") else m.main()
    except (_Stop, SystemExit):
        pass
    finally:
        ap_mod.ArgumentParser.parse_args = orig
    got.pop("out", None)
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--defaults-from", nargs="*", default=[str(Path(__file__).resolve().parents[1] / "train_student.py"),
                                                            str(Path(__file__).resolve().parent / "train_mcd.py")])
    a = ap.parse_args(argv)
    defaults = {}
    for f in a.defaults_from:
        defaults.update({k: v for k, v in parser_defaults(f).items() if k not in defaults})
    bad = diff(json.loads(Path(a.ref).read_text()), json.loads(Path(a.run).read_text()), defaults)
    if bad:
        print(f"CONFIG DIFF REFUSED ({len(bad)}):"); [print("  " + b) for b in bad]
        return 3
    print("CONFIG DIFF OK: only the seed, MCD flags and machine paths differ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
