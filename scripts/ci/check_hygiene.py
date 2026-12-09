#!/usr/bin/env python3
"""Repository hygiene: what must never be committed here.

The experiments use credentialed data (MIMIC-IV and MIMIC-IV-Note; MDACE's MIMIC-III notes) that may not be
redistributed, and the job scripts ran on machines whose names and credentials are not public. This check reads every
tracked file and fails on:

  - a path that holds data, run artifacts or private working files (data/, artifacts/, runs/, local/, *.local.*, .env,
    a logbook);
  - a file type outside the allowed set (code, text and configuration; no tables, arrays, checkpoints or archives);
  - a file over 1 MiB, the numbers pipeline's two outputs excepted;
  - a MIMIC-IV note identifier, in the text or in the file name, also inside a longer name (note3_<note_id>_v1);
  - a de-identification placeholder beyond the files that handle it, counted per file: MIMIC-IV's (three underscores,
    PLACEHOLDER_OK) and MIMIC-III's (a bracket and two asterisks on each side, MIMIC3_OK);
  - several of a discharge summary's section headers in one file;
  - a notebook with outputs;
  - a private key (PEM or PGP) or an access token;
  - a personal home directory (/Users/<name> or /home/<name>; the default users of a rented box and of a CI runner,
    ubuntu and runner, are not personal).

It prints file names (a note identifier in a name replaced by <note_id>) and line numbers, never the matching text. A file that must be an exception is listed below with
the reason, in the same change.

Usage: python scripts/ci/check_hygiene.py            (standard library only; reads `git ls-files`)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MiB = 1 << 20

FORBIDDEN_PATHS = [
    (re.compile(r"(^|/)data/"), "a data folder"),
    (re.compile(r"(^|/)artifacts/"), "a run-artifacts folder"),
    (re.compile(r"(^|/)runs/"), "a training-runs folder"),
    (re.compile(r"^local/"), "the private working folder"),
    (re.compile(r"(^|/)[^/]*\.local(\.[^/]*)?$"), "a private local file (*.local.*: site values, notes)"),
    (re.compile(r"(^|/)\.env(\.[^/]*)?$"), "an environment file"),
    (re.compile(r"(^|/)LOGBOOK[^/]*$", re.I), "a run logbook (kept privately: it records per-note details)"),
]
ALLOWED_SUFFIXES = {".py", ".sh", ".sbatch", ".tex", ".md", ".json", ".txt", ".cff", ".toml", ".yml", ".yaml", ".ipynb"}
ALLOWED_NAMES = {"LICENSE", "NOTICE", "CODEOWNERS", ".gitignore", ".gitkeep", ".gitattributes"}
LARGE_OK = {"results/numbers.json": 16 * MiB, "results/numbers.tex": 8 * MiB}    # the numbers pipeline's outputs

NOTE_ID = re.compile(r"(?<![0-9])\d{8}-(?:DS|RR)-\d+")         # MIMIC-IV-Note note_id, also inside note3_<id>_v1
PLACEHOLDER = re.compile("(?<!_)" + "_" * 3 + "(?!_)")             # MIMIC-IV's de-identification placeholder
PLACEHOLDER_OK = {                                                # code and tests that handle it; synthetic text only
    "PLAN/DT-007-EXPLAIN.md": 1,
    "scripts/dt005/event_audit_sheet.py": 2,
    "scripts/dt005/event_audit_sheet_a1.py": 4,
    "scripts/dt007/README.md": 1,
    "scripts/dt007/mdace_build.py": 3,
    "scripts/dt007/mdace_read.py": 1,
    "tests/test_dt007_e.py": 5,
}
# MIMIC-III's de-identification brackets (MDACE's notes); not a bold Markdown link, which a parenthesis follows
MIMIC3_PLACEHOLDER = re.compile(r"\[\*\*[^\n\]]*?\*\*\](?!\()")
MIMIC3_OK = {                                                     # docs, code and tests that describe it; synthetic
    "PLAN/DT-004-GENERALITY.md": 1,
    "PLAN/DT-007-EXPLAIN.md": 1,
    "scripts/dt007/mdace_build.py": 2,
    "tests/test_dt007_e.py": 3,
}
SECTION_HEADERS = [                                                 # a header is the words, then a colon; any case
    re.compile(r"\b" + r"\s+".join(h.split("_")) + r"\s*:", re.I) for h in (
        "chief_complaint", "history_of_present_illness", "past_medical_history", "brief_hospital_course",
        "discharge_medications", "discharge_diagnosis", "discharge_disposition", "discharge_instructions",
        "discharge_condition", "followup_instructions", "physical_exam", "pertinent_results",
        "major_surgical_or_invasive_procedure", "social_history", "family_history", "medications_on_admission",
        "admission_date", "discharge_date", "date_of_birth", "unit_no")]
MAX_SECTION_HEADERS = 2                                           # three or more in one file look like a note
SECRETS = [
    (re.compile("-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?" + "-----"), "a private key"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub" r"_pat_[A-Za-z0-9_]{60,}"), "a GitHub token"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"), "a Hugging Face token"),
    (re.compile(r"\bsk-(?:ant|proj)-[A-Za-z0-9_-]{20,}"), "an API key"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "an AWS access key id"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "a Slack token"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "a Google API key"),
]
HOME_DIR = re.compile(r"/(?:Users|home)/(?!ubuntu\b|runner\b)[A-Za-z][\w.-]*")


def tracked():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p)


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def annotation_data(s):                                     # GitHub workflow-command escaping: the message
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def annotation_property(s):                                 # ... and a property value (file=..., title=...)
    return annotation_data(s).replace(":", "%3A").replace(",", "%2C")


def counted(path, text, pattern, allowed, what, problem):
    found = [m.start() for m in pattern.finditer(text)]
    if len(found) > allowed.get(path, 0):
        problem(f"{what} {len(found)} time(s), {allowed.get(path, 0)} allowed for this file", line_of(text, found[0]))


def check_file(path, problems):
    def problem(msg, line=None):
        problems.append((path, line, msg))

    if NOTE_ID.search(path):
        problem("a MIMIC note identifier in the file name")
    for pattern, what in FORBIDDEN_PATHS:
        if pattern.search(path):
            problem(f"{what} must not be committed")
    name = Path(path).name
    if Path(path).suffix.lower() not in ALLOWED_SUFFIXES and name not in ALLOWED_NAMES:
        problem("file type not allowed here (code, text and configuration only); if it holds no data, add it to "
                "ALLOWED_SUFFIXES in scripts/ci/check_hygiene.py")
    full = ROOT / path
    if full.is_symlink() or not full.is_file():
        problem("not a regular file (a link or a submodule)")
        return
    size = full.stat().st_size
    if size > LARGE_OK.get(path, MiB):
        problem(f"{size / MiB:.1f} MiB: over the {LARGE_OK.get(path, MiB) / MiB:.0f} MiB limit")
    try:
        text = full.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        problem("not UTF-8 text")
        return
    for m in NOTE_ID.finditer(text):
        problem("a MIMIC note identifier", line_of(text, m.start()))
    counted(path, text, PLACEHOLDER, PLACEHOLDER_OK, "MIMIC-IV's de-identification placeholder (three underscores)",
            problem)
    counted(path, text, MIMIC3_PLACEHOLDER, MIMIC3_OK,
            "MIMIC-III's de-identification placeholder (a bracket and two asterisks on each side)", problem)
    headers = [m for m in (h.search(text) for h in SECTION_HEADERS) if m]
    if len(headers) > MAX_SECTION_HEADERS:
        problem(f"{len(headers)} discharge-summary section headers in one file",
                line_of(text, min(m.start() for m in headers)))
    for pattern, what in SECRETS:
        for m in pattern.finditer(text):
            problem(what, line_of(text, m.start()))
    for m in HOME_DIR.finditer(text):
        problem("a personal home directory (use an environment variable or a relative path)", line_of(text, m.start()))
    if path.endswith(".ipynb"):
        try:
            cells = json.loads(text).get("cells", [])
        except ValueError:
            problem("a notebook that is not valid JSON")
            return
        if any(c.get("outputs") or c.get("execution_count") for c in cells if c.get("cell_type") == "code"):
            problem("a notebook with outputs: clear them before committing (outputs can carry data)")


def main():
    files = tracked()
    problems = []
    for path in files:
        check_file(path, problems)
    for name, allowed in (("PLACEHOLDER_OK", PLACEHOLDER_OK), ("MIMIC3_OK", MIMIC3_OK)):
        for p in sorted(p for p in allowed if p not in files):
            problems.append(("scripts/ci/check_hygiene.py", None, f"{name} lists {p}, which is not tracked"))
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    for path, line, msg in problems:
        shown = NOTE_ID.sub("<note_id>", path)  # a file name can itself hold a note identifier
        if annotate:
            print(f"::error file={annotation_property(shown)}{f',line={line}' if line else ''},"
                  f"title=Repository hygiene::{annotation_data(f'{shown}: {msg}')}")
        else:
            print(f"{shown}{f':{line}' if line else ''}: {msg}")
    if problems:
        print(f"hygiene: {len(problems)} problem(s) in {len({p for p, _, _ in problems})} file(s)")
        return 1
    print(f"hygiene: {len(files)} tracked files clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
