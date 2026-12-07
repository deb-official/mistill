#!/usr/bin/env python3
"""DT-004: a dated AMENDMENT to DT-004/ARTIFACTS.lock.json (which is written once and refuses to be rewritten): pins, by full sha256, scripts
added after the lock — before any output they produce (memo B2 §1b implementation gates; the author's review of 2026-10-24). Each amendment is
its own file, DT-004/ARTIFACTS.lock.amend-<n>.json, naming the base lock's sha256 and the code commit; `--verify` recomputes every amendment.

  python scripts/dt004/dt004_lock_amend.py --durable $D --note "Stage 7 launchers + checks" scripts/dt004/dt004_eval.sbatch ...
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--durable", required=True); ap.add_argument("--note", default=""); ap.add_argument("--verify", action="store_true")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args(); A = Path(a.durable) / "artifacts/DT-004"; base = A / "ARTIFACTS.lock.json"
    if a.verify:
        bad = []
        for f in sorted(A.glob("ARTIFACTS.lock.amend-*.json")):
            m = json.loads(f.read_text())
            if m["base_lock_sha256"] != sha(base):
                bad.append(f"{f.name}: base lock changed")
            bad += [f"{f.name}:{k}" for k, v in m["code_sha256"].items() if sha(REPO / k) != v]
        print("VERIFY", "OK" if not bad else "MISMATCH", bad); return 1 if bad else 0
    if not a.files:
        sys.exit("no files")
    n = len(list(A.glob("ARTIFACTS.lock.amend-*.json"))) + 1
    out = A / f"ARTIFACTS.lock.amend-{n}.json"
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"amendment": n, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code_commit": commit, "note": a.note,
           "base_lock_sha256": sha(base), "code_sha256": {f: sha(REPO / f) for f in a.files}}
    out.write_text(json.dumps(rec, indent=1))
    print(f"wrote {out}: {len(a.files)} files at {commit[:12]}"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
