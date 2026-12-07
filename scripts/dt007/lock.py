#!/usr/bin/env python3
"""DT-007 locks (PLAN/DT-007-EXPLAIN.md §4 item 9): the sha256 of every code file a stage runs or imports (repo-relative) and of every
input file it reads (absolute), written BEFORE the stage's first output; the launcher and the reader refuse on any mismatch. A change
is a new file and a re-lock, recorded in the PLAN first (playbook rule 74) -- this script never rewrites an existing lock.

  python scripts/dt007/lock.py write --out $A/DT-007/B/LOCK.json --repo . --code scripts/dt007/evidence_heads.py ... --inputs /abs/a /abs/b
  python scripts/dt007/lock.py check --lock $A/DT-007/B/LOCK.json --repo .        (exit 3 and the list on a mismatch)
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(out, repo, code, inputs, rule=""):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"exists, never rewritten: {out}")
    repo = Path(repo).resolve()
    missing = [c for c in code if not (repo / c).is_file()] + [i for i in inputs if not Path(i).is_file()]
    if missing:
        raise SystemExit(f"cannot lock, missing: {missing}")
    lock = {"rule": rule, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "code_commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "code_sha256": {c: sha(repo / c) for c in code}, "input_sha256": {i: sha(i) for i in inputs}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lock, indent=1))
    return lock


def check(lock_path, repo):
    """[mismatch descriptions]; empty = every locked file matches."""
    lock = json.loads(Path(lock_path).read_text()); repo = Path(repo).resolve(); bad = []
    for c, h in lock["code_sha256"].items():
        p = repo / c
        if not p.is_file():
            bad.append(f"missing {c}")
        elif sha(p) != h:
            bad.append(f"changed {c}")
    for i, h in lock["input_sha256"].items():
        if not Path(i).is_file():
            bad.append(f"missing {i}")
        elif sha(i) != h:
            bad.append(f"changed {i}")
    return bad


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write"); w.add_argument("--out", required=True); w.add_argument("--repo", default=".")
    w.add_argument("--code", nargs="+", required=True); w.add_argument("--inputs", nargs="*", default=[]); w.add_argument("--rule", default="")
    c = sub.add_parser("check"); c.add_argument("--lock", required=True); c.add_argument("--repo", default=".")
    a = ap.parse_args()
    if a.cmd == "write":
        lk = write(a.out, a.repo, a.code, a.inputs, a.rule)
        print(f"locked {len(lk['code_sha256'])} code files + {len(lk['input_sha256'])} inputs at {lk['code_commit'][:10]} -> {a.out}")
        return 0
    bad = check(a.lock, a.repo)
    if bad:
        print("LOCK MISMATCH:\n  " + "\n  ".join(bad)); return 3
    print(f"lock OK: {a.lock}"); return 0


if __name__ == "__main__":
    sys.exit(main())
