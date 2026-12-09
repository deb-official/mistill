#!/usr/bin/env python3
"""Writes a Markdown summary of a pytest run for the CI job page: the counts, every failure and error with the first
line of its message, every skipped test with its reason, the slowest tests, and the library's coverage.

Usage: python scripts/ci/junit_summary.py <junit.xml> [<coverage.xml>]      (standard library only)
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SLOWEST = 10


def first_line(text, limit=300):
    line = (text or "").strip().split("\n")[0]
    return (line[:limit] + " …") if len(line) > limit else line


def cell(text):
    return text.replace("|", "\\|")


def parse(path):
    try:
        return ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None


def tests(path):
    out = ["### Tests", ""]
    root = parse(path) if path.is_file() else None
    if root is None:
        return out + [f"No readable test report ({path}): the tests did not run to the end.", ""]
    cases = list(root.iter("testcase"))
    failed, errors, skipped = [], [], []
    for c in cases:
        name = f"{c.get('classname', '')}::{c.get('name', '')}".lstrip(":")
        for tag, into in (("failure", failed), ("error", errors), ("skipped", skipped)):
            node = c.find(tag)
            if node is not None:
                into.append((name, first_line(node.get("message") or node.text)))
    # a case can carry two outcomes (a skip, then an error in teardown): it is listed under both, and is not passed
    passed = sum(1 for c in cases if all(c.find(t) is None for t in ("failure", "error", "skipped")))
    seconds = sum(float(c.get("time") or 0) for c in cases)
    out += ["| passed | failed | errors | skipped | time |", "|---:|---:|---:|---:|---:|",
            f"| {passed} | {len(failed)} | {len(errors)} | {len(skipped)} | {seconds / 60:.1f} min |", ""]
    for title, rows in (("Failed", failed), ("Errors", errors), ("Skipped", skipped)):
        if rows:
            out += [f"**{title}**", ""] + [f"- `{n}`: {cell(m)}" for n, m in rows] + [""]
    slow = sorted(cases, key=lambda c: -float(c.get("time") or 0))[:SLOWEST]
    out += ["<details><summary>Slowest tests</summary>", "", "| test | seconds |", "|---|---:|"]
    out += [f"| `{cell(c.get('classname', '') + '::' + c.get('name', ''))}` | {float(c.get('time') or 0):.1f} |"
            for c in slow]
    return out + ["", "</details>", ""]


def coverage(path):
    if not path or not path.is_file():
        return []
    root = parse(path)
    if root is None:
        return ["### Coverage of `src/mistill`", "", f"The coverage report ({path}) is not readable.", ""]
    line, branch = float(root.get("line-rate", 0)), float(root.get("branch-rate", 0))
    return ["### Coverage of `src/mistill`", "",
            f"{100 * line:.1f}% of lines and {100 * branch:.1f}% of branches over every test, the script-style "
            "tests included (they run in their own interpreters, which coverage follows).", ""]


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    junit = Path(sys.argv[1])
    cov = Path(sys.argv[2]) if len(sys.argv) == 3 else None
    print("\n".join(tests(junit) + coverage(cov)))


if __name__ == "__main__":
    main()
