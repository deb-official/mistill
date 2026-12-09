#!/usr/bin/env python3
"""Pre-registration integrity: the code each locked comparison ran is the code in this repository.

Each lock in PLAN/locks/ records the sha256 of the files its comparison runs, and locks and plans cite some files by a
prefix of their sha256. PLAN/locks/integrity.json lists every such file, and every lock file, with its sha256 here and,
where that differs from what a lock records, why: a site value replaced by a variable, a change made after the lock in
the development history, or a change between two locks that record different versions of the file.
PLAN/locks/README.md describes each. This check

  1. recomputes the sha256 of every listed file and compares it with integrity.json (lock files never change);
  2. checks that every file hash in every lock (`"path": "<sha256>"`) is listed, with the hash the lock records, and
     that no file a lock records was removed;
  3. checks that a listed file whose sha256 differs from a lock, or no longer starts with a prefix that a lock or a
     plan cites, says why;
  4. recomputes each pre-registered section hash that a lock records (DT-010 Section 2) from the plan.

A failure means a locked file changed. Locked files stay byte for byte as the comparisons ran them; if a change is
unavoidable (a site value), record it in PLAN/locks/README.md and run `python scripts/ci/check_locks.py --update`,
which rewrites integrity.json and marks TODO each difference that is new, or whose file, locks or citations changed,
until its reason is written (or confirmed). --update refuses to accept an edited lock: an amendment is a new lock file.

Usage: python scripts/ci/check_locks.py [--update]          (standard library only)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "PLAN/locks/integrity.json"
NOT_LOCKS = {"PLAN/locks/README.md", MANIFEST}            # files in PLAN/locks/ that are not locks
NOT_CITING = NOT_LOCKS                                      # their hashes describe the locks; they are not citations
SECTIONS = [                                                # pre-registered sections whose hash a lock records
    {"file": "PLAN/DT-010-POSITIVE-CONTROL.md", "from": "## 2.", "to": "## 3.",
     "lock": "PLAN/locks/DT-010.lock.json", "key": "section2_sha256"},
]
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX_RUN = re.compile(r"(?<![0-9a-f])[0-9a-f]{8,64}(?![0-9a-f])")
TODO = "TODO"


def tracked():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
        return sorted(p for p in out.split("\0") if p)
    except (OSError, subprocess.CalledProcessError):        # not a git checkout (e.g. a release archive)
        return sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                      if p.is_file() and not p.relative_to(ROOT).parts[0].startswith((".git", "local")))


def data(path):
    return (ROOT / path).read_bytes()


def sha256(path):
    return hashlib.sha256(data(path)).hexdigest()


def blob(path):                                             # the git blob id: what `git hash-object` prints
    d = data(path)
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


def text(path):
    try:
        return data(path).decode("utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def lock_files(files):
    return [p for p in files if p.startswith("PLAN/locks/") and p not in NOT_LOCKS]


def lock_entries(files):
    """{path: {lock: [sha256, ...]}}: every `"path": "<sha256>"` pair, at any depth of a JSON lock, whose path is
    tracked, in the lock's order (a lock's amendments may record a later hash of the same file)."""
    present, out = set(files), {}

    def walk(lock, o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in present and isinstance(v, str) and HEX64.fullmatch(v):
                    hs = out.setdefault(k, {}).setdefault(lock, [])
                    if v not in hs:
                        hs.append(v)
                walk(lock, v)
        elif isinstance(o, list):
            for x in o:
                walk(lock, x)

    for lock in lock_files(files):
        if lock.endswith(".json"):
            walk(lock, json.loads(data(lock)))
    return out


def removed_lock_paths(files):
    """[(path, lock)]: a `"path": "<sha256>"` pair in a lock whose path lies in one of this repository's top-level
    folders but is not tracked: a file a lock records was removed. (Data and run artifacts, which locks also record,
    live in folders that are never committed.) A key may carry a note after its path, after a space
    (DT-004-LOCK.json: "<path> §1b"); the path is what is checked."""
    present, out = set(files), []
    tops = {p.split("/")[0] for p in files if "/" in p}

    def walk(lock, o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and HEX64.fullmatch(v) and k not in present:
                    path = k.split(" ", 1)[0]  # the key without a note after the path
                    if "/" in path and path not in present and path.split("/")[0] in tops:
                        out.append((k, lock))
                walk(lock, v)
        elif isinstance(o, list):
            for x in o:
                walk(lock, x)

    for lock in lock_files(files):
        if lock.endswith(".json"):
            walk(lock, json.loads(data(lock)))
    return out


def annotation_data(s):                                     # GitHub workflow-command escaping: the message
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def annotation_property(s):                                 # ... and a property value (file=..., title=...)
    return annotation_data(s).replace(":", "%3A").replace(",", "%2C")


def differs(path, entry, current):
    """Whether the file's sha256 is none of the hashes a lock records for it (the original or an amendment's), or
    starts with none of the prefixes cited for it."""
    if any(current not in hs for hs in entry.get("locked", {}).values()):
        return True
    ids = (current, blob(path))
    return any(not any(i.startswith(pre) for i in ids) for pre in entry.get("cited", {}).values())


def section_hash(section):
    lines = data(section["file"]).decode("utf-8").split("\n")
    start = next(i for i, x in enumerate(lines) if x.startswith(section["from"]))
    end = next(i for i, x in enumerate(lines) if x.startswith(section["to"]))
    return hashlib.sha256(("\n".join(lines[start:end]) + "\n").encode()).hexdigest()


def citations(files, hashes, locked):
    """{path: {citing file: prefix}}: runs of 8 to 64 hex digits in another tracked text file that begin one of the
    path's hashes (its sha256 and git blob id here, and the sha256 its locks record); the longest run per citing file.
    A lock that records the path in its map (`locked`) is not counted again as a citation."""
    by_prefix = {}
    for p, hs in hashes.items():
        for h in hs:
            for n in range(8, len(h) + 1):
                by_prefix.setdefault(h[:n], set()).add(p)
    out = {}
    for q in files:
        t = None if q in NOT_CITING else text(q)
        for m in HEX_RUN.finditer(t or ""):
            for p in by_prefix.get(m.group(0), ()):
                if p != q and q not in locked.get(p, {}) and len(m.group(0)) > len(out.setdefault(p, {}).get(q, "")):
                    out[p][q] = m.group(0)
    return out


def check(files):
    manifest = json.loads(data(MANIFEST))
    listed, errors, current = manifest["files"], [], {}
    for p, e in listed.items():
        if not (ROOT / p).is_file():
            errors.append((p, "listed in integrity.json but missing"))
            continue
        current[p] = sha256(p)
        if current[p] != e["sha256"]:
            errors.append((p, f"sha256 is {current[p][:12]}, integrity.json records {e['sha256'][:12]}: a locked file "
                              "changed (see the docstring of scripts/ci/check_locks.py)"))
    for p, locks in lock_entries(files).items():
        recorded = listed.get(p, {}).get("locked", {})
        for lock, hs in locks.items():
            if recorded.get(lock) != hs:
                errors.append((p, f"{lock} records {', '.join(h[:12] for h in hs)}, integrity.json does not: run "
                                  "scripts/ci/check_locks.py --update"))
    for p, lock in removed_lock_paths(files):
        errors.append((p, f"{lock} records this file's sha256, but it is not in the repository: a locked file was "
                          "removed"))
    for lock in lock_files(files):
        if lock not in listed:
            errors.append((lock, "a lock file not listed in integrity.json: run scripts/ci/check_locks.py --update"))
    n_differ = 0
    for p, e in listed.items():
        if p not in current:
            continue
        why = e.get("differs", "").strip()
        if differs(p, e, current[p]):
            n_differ += 1
            if not why or why.startswith(TODO):
                errors.append((p, "differs from a lock or a citation, and integrity.json does not say why"))
        elif why:
            errors.append((p, "integrity.json says this file differs, but it matches every lock and citation: run "
                              "scripts/ci/check_locks.py --update"))
    for s in SECTIONS:
        want = json.loads(data(s["lock"]))[s["key"]]
        got = section_hash(s)
        if got != want:
            errors.append((s["file"], f"the section from '{s['from']}' to '{s['to']}' hashes to {got[:12]}; "
                                      f"{s['lock']} records {want[:12]} ({s['key']}): a pre-registered section changed"))
    for path, msg in errors:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::error file={annotation_property(path)},title=Pre-registration lock::"
                  f"{annotation_data(f'{path}: {msg}')}")
        else:
            print(f"{path}: {msg}")
    if errors:
        print(f"locks: {len(errors)} problem(s)")
        return 1
    n_hashed = sum(1 for e in listed.values() if e.get("locked") or e.get("cited"))
    print(f"locks: {len(listed)} files match integrity.json: {n_hashed} that a lock records or a lock or plan cites "
          f"({n_hashed - n_differ} identical to every lock and citation, {n_differ} differ with a recorded reason), "
          f"and {len(listed) - n_hashed} more lock files; {len(SECTIONS)} pre-registered section(s) unchanged")
    return 0


def update(files):
    old = json.loads(data(MANIFEST))["files"] if (ROOT / MANIFEST).is_file() else {}
    locked = lock_entries(files)
    hashes = {p: [sha256(p), blob(p), *(h for hs in locked.get(p, {}).values() for h in hs)] for p in files}
    cited = citations(files, hashes, locked)
    missing = sorted(p for p in old if not (ROOT / p).is_file())
    if missing:
        sys.exit("listed in integrity.json but missing (a locked file was removed): " + ", ".join(missing))
    edited = sorted(p for p in lock_files(files) if p in old and old[p]["sha256"] != sha256(p))
    if edited:
        sys.exit("a lock file changed (a lock is never edited; an amendment is a new lock file): " + ", ".join(edited))
    out, todo = {}, []
    for p in sorted(set(old) | set(locked) | set(cited) | set(lock_files(files))):
        e = {"sha256": sha256(p)}
        if locked.get(p):
            e["locked"] = dict(sorted(locked[p].items()))
        cites = {q: pre for q, pre in old.get(p, {}).get("cited", {}).items() if pre in (text(q) or "")}
        cites.update(cited.get(p, {}))
        if cites:
            e["cited"] = dict(sorted(cites.items()))
        if differs(p, e, e["sha256"]):
            prev = old.get(p, {})
            reason = prev.get("differs", "")
            unchanged = all(prev.get(k) == e.get(k) for k in ("sha256", "locked", "cited"))
            if not reason:
                e["differs"] = f"{TODO}: say why this file differs from its lock"
            elif unchanged or reason.startswith(TODO):
                e["differs"] = reason
            else:                       # the reason was written for another version of the file, its locks or citations
                e["differs"] = f"{TODO}: the file, its locks or its citations changed; check this reason: {reason}"
            if e["differs"].startswith(TODO):
                todo.append(p)
        out[p] = e
    doc = {"about": "The files whose sha256 a pre-registration lock records or a lock or plan cites, and every lock file, "
                    "with their sha256 in this repository; `differs` says why a file differs from its lock. Checked by "
                    "scripts/ci/check_locks.py, which also rewrites this file (--update). See PLAN/locks/README.md.",
           "files": out}
    (ROOT / MANIFEST).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST}: {len(out)} files")
    for p in todo:
        print(f"{p}: differs from its lock; write the reason in its `differs` field")
    return 1 if todo else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--update", action="store_true", help="rewrite PLAN/locks/integrity.json from the tree and the locks")
    files = tracked()
    return update(files) if ap.parse_args().update else check(files)


if __name__ == "__main__":
    sys.exit(main())
