#!/usr/bin/env python3
"""DT-006 step 3, A1-FC: derive the forced-choice ("FC") condition sets from the LOCKED evidence-flip condition sets,
mechanically. Pre-registered design: paper repo reviews/results/A1-FC-forced-choice.md §1 (item 2).

A locked set lives at <data-root>/<source-prefix>_<cond>/ for cond in original / flipped / irrelevant / order
(ef_build_cases.py): per case <case>/{prompt.txt, spans.json, note.txt}, manifest.jsonl, inventory.json. The FC set
of a condition, per case:
  note.txt      byte-identical to the source condition's note (nothing is re-authored);
  prompt.txt    the clinical layout (mistill.prompts.build_prompt: HEADER, one "CODE — description" line per
                candidate, NOTE_MARK, the note) with the candidate block reduced to the PAIR -- [A, B] in the original,
                flipped and irrelevant conditions, [B, A] in the order condition (the position-bias guard) -- using the
                descriptions displayed in the source prompt's candidate block (inventory.json as the fallback; neither
                = fatal), and the instruction replaced by FC_INSTRUCTION (one form, fixed in the design; no variant);
  spans.json    the three candidate channels recomputed for the pair; EVERY evidence / sham channel of the source
                spans.json (evidence_a, evidence_b, evidence, sham, ...) carried over shifted by the constant offset
                (new note start - source note start), each shifted span verified to cover the same text as the source
                span in the source prompt; note_offset = the new note start.
  manifest.jsonl  the source rows in the source order with n_candidates = 2, pos_A / pos_B recomputed (0 / 1; 1 / 0
                in order), prompt_sha256 / prompt_chars recomputed, source_prompt_sha256 (verified against the source
                file), source_pos_A / source_pos_B, fc_instruction_sha256; `expected` unchanged (A / B / A / A);
                n_prompt_tokens (a source count of the full-list prompt) is moved to source_n_prompt_tokens.
  inventory.json  copied unchanged (the locked scoring inventory: ef_score's valid set).
<data-root>/<out-prefix>_BUILD.json records the source prefix, the counts per condition, the instruction hash, the
builder's git commit and the timestamp. Integrity checks before anything is written: the four source manifests share
one case order; every source prompt rebuilds byte for byte from its parsed candidate block + note.txt under the
clinical INSTRUCTION (so the parse is exact); the local builder reproduces build_prompt byte for byte on the pair;
the source row's prompt_sha256 matches the file. Refuses to overwrite an existing out-prefix set unless --force.
Deterministic and idempotent. stdout: counts, hashes and paths only -- the notes are MIMIC-derived; no note or prompt
text is ever printed.

  python scripts/rebuttal/ef_fc_build.py --data-root $D/data/mimic4 --source-prefix ef_conf --out-prefix ef_confFC \
      --cases $A/efconf/cases.jsonl --ledger $A/efconf/approval_ledger.csv --accepted-only
"""
from __future__ import annotations

import argparse, hashlib, json, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ef_common import CONDS, EXPECTED, load_cases, load_jsonl, set_dir                     # noqa: E402
from mistill.prompts import HEADER, INSTRUCTION, NOTE_MARK, SEP, build_prompt, spans_from_prompt  # noqa: E402

FC_INSTRUCTION = (
    "You are an expert clinical coder. Exactly one of the two candidate diagnosis codes listed above is supported by "
    "the discharge summary below. Decide which one from the clinical evidence in the summary. Reason step by step, "
    "then return your final answer as a JSON list containing that single code string, e.g. [\"I50.9\"]."
)
CANDIDATE_CHANNELS = ("code", "desc", "line")       # recomputed for the pair
NOTE_OFFSET_KEY = "note_offset"                      # recomputed
PAIR_ORDER = {"original": ("A", "B"), "flipped": ("A", "B"), "irrelevant": ("A", "B"), "order": ("B", "A")}


def sha16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build_prompt_with_instruction(inventory, note, instruction):
    """build_prompt's layout (HEADER, "CODE — description" lines, NOTE_MARK, note, two newlines, the instruction, a
    newline) with the instruction as a parameter. With `instruction=INSTRUCTION` it reproduces build_prompt byte for
    byte (asserted by `self_check` and tests/test_ef_fc_build.py); prompts.py itself is not touched."""
    parts, code_s, desc_s, line_s = [HEADER], {}, {}, {}
    pos = len(HEADER)
    for code, description in inventory:
        line = f"{code}{SEP}{description}\n"
        code_s[code] = [pos, pos + len(code)]
        desc_s[code] = [pos + len(code) + len(SEP), pos + len(line) - 1]
        line_s[code] = [pos, pos + len(line) - 1]
        parts.append(line)
        pos += len(line)
    parts.append(f"{NOTE_MARK}{note}\n\n{instruction}\n")
    return "".join(parts), {"code": code_s, "desc": desc_s, "line": line_s}


def self_check(pair, note):
    """The local builder under the clinical INSTRUCTION == mistill.prompts.build_prompt, prompt and spans."""
    p0, s0 = build_prompt(pair, note)
    p1, s1 = build_prompt_with_instruction(pair, note, INSTRUCTION)
    assert p0 == p1 and s0 == s1, "local builder does not reproduce build_prompt byte for byte"
    assert spans_from_prompt(p1) == s1, "spans_from_prompt does not recover the builder's channels"


def parse_candidates(prompt):
    """The displayed candidate block as [(code, description)] in display order (the source of the pair's descriptions)."""
    assert prompt.startswith(HEADER), "source prompt does not start with the expected header"
    block = prompt[len(HEADER):prompt.index(NOTE_MARK)]
    out = []
    for line in block.splitlines():
        if SEP in line:
            code, desc = line.split(SEP, 1)
            out.append((code, desc))
    return out


def note_start(prompt):
    return prompt.index(NOTE_MARK) + len(NOTE_MARK)


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE.parent, capture_output=True, text=True)
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE.parent, capture_output=True, text=True)
        return r.stdout.strip() or None, bool(d.stdout.strip())
    except Exception:
        return None, None


def read_source_case(sdir, row, inv_desc):
    """One source case dir -> (prompt, note, spans, candidates); every integrity check of the locked set."""
    cid = row["example_id"]
    prompt, note = (sdir / cid / "prompt.txt").read_text(), (sdir / cid / "note.txt").read_text()
    spans = json.loads((sdir / cid / "spans.json").read_text())
    assert sha16(prompt) == row["prompt_sha256"], f"{sdir.name}/{cid}: prompt.txt does not match the manifest's prompt_sha256"
    assert len(prompt) == row["prompt_chars"], f"{sdir.name}/{cid}: prompt_chars mismatch"
    cands = parse_candidates(prompt)
    rebuilt, _ = build_prompt(cands, note)
    assert rebuilt == prompt, f"{sdir.name}/{cid}: the source prompt does not rebuild from its candidate block + note.txt (not a build_prompt prompt)"
    m0 = note_start(prompt)
    assert prompt[m0:m0 + len(note)] == note
    assert spans.get(NOTE_OFFSET_KEY, m0) == m0, f"{sdir.name}/{cid}: spans.json note_offset {spans.get(NOTE_OFFSET_KEY)} != {m0}"
    assert len(cands) == row["n_candidates"], f"{sdir.name}/{cid}: n_candidates {row['n_candidates']} != {len(cands)} displayed"
    return prompt, note, spans, cands


def pair_descriptions(cands_by_cond, A, B, inv_desc, cid):
    """desc_A, desc_B: the descriptions displayed in the source prompts (identical across the four conditions),
    inventory.json as the fallback; neither = fatal."""
    out = {}
    for code in (A, B):
        seen = {desc for cands in cands_by_cond.values() for c, desc in cands if c == code}
        assert len(seen) <= 1, f"{cid}: {code} is displayed with {len(seen)} different descriptions across the source conditions"
        if seen:
            out[code] = seen.pop()
        elif code in inv_desc:
            out[code] = inv_desc[code]
        else:
            sys.exit(f"FATAL {cid}: no description for {code} in the source prompts or inventory.json")
    return out[A], out[B]


def shift_channels(src_spans, src_prompt, new_prompt, delta, cid, cond):
    """Every non-candidate channel of the source spans.json shifted by `delta`; each shifted span's text in the new
    prompt must equal the source span's text in the source prompt."""
    out, n_spans = {}, 0
    src_m0 = note_start(src_prompt)
    for key, val in src_spans.items():
        if key in CANDIDATE_CHANNELS or key == NOTE_OFFSET_KEY:
            continue
        if not isinstance(val, list) or not all(isinstance(sp, (list, tuple)) and len(sp) == 2 for sp in val):
            sys.exit(f"FATAL {cond}/{cid}: spans.json channel {key!r} is not a list of [start, end] spans")
        shifted = []
        for a, b in val:
            a, b = int(a), int(b)
            assert src_m0 <= a <= b, f"{cond}/{cid}: {key} span [{a}, {b}) is not in the note region (note starts at {src_m0})"
            assert new_prompt[a + delta:b + delta] == src_prompt[a:b], f"{cond}/{cid}: shifted {key} span [{a}, {b}) does not cover the same text"
            shifted.append([a + delta, b + delta]); n_spans += 1
        out[key] = shifted
    return out, n_spans


def build_fc_sets(data_root, source_prefix, out_prefix, case_ids=None, force=False, conds=CONDS):
    """Build <data_root>/<out_prefix>_<cond>/ for every cond from <data_root>/<source_prefix>_<cond>/. Returns the
    BUILD record (counts, hashes, paths; no text)."""
    data_root = Path(data_root)
    src = {c: set_dir(data_root, source_prefix, c) for c in conds}
    dst = {c: set_dir(data_root, out_prefix, c) for c in conds}
    build_path = data_root / f"{out_prefix}_BUILD.json"
    for c in conds:
        assert (src[c] / "manifest.jsonl").exists(), f"missing source set {src[c]}"
    existing = [str(p) for p in list(dst.values()) + [build_path] if p.exists()]
    if existing and not force:
        sys.exit(f"REFUSED: {len(existing)} existing out-prefix path(s) ({existing[0]} ...); pass --force to rebuild")
    mans = {c: load_jsonl(src[c] / "manifest.jsonl") for c in conds}
    ids = [r["example_id"] for r in mans[conds[0]]]
    for c in conds[1:]:
        assert [r["example_id"] for r in mans[c]] == ids, f"case order differs between {conds[0]} and {c}"
    assert len(set(ids)) == len(ids), "duplicate case ids in the source manifest"
    if case_ids is not None:
        want = set(case_ids)
        missing = sorted(want - set(ids))
        assert not missing, f"{len(missing)} requested cases are not in the source manifests: {missing[:5]}"
        ids = [i for i in ids if i in want]
    inv_text = (src[conds[0]] / "inventory.json").read_text()
    inv_desc = {c: d for c, d in json.loads(inv_text)}
    for c in conds[1:]:
        assert (src[c] / "inventory.json").read_text() == inv_text, f"inventory.json differs between {conds[0]} and {c}"
    rows_by_cond = {c: {r["example_id"]: r for r in mans[c]} for c in conds}
    fc_sha = sha256(FC_INSTRUCTION)
    # ---- build everything in memory first (any failure leaves the data root untouched)
    out_rows, out_files, n_spans_total = {c: [] for c in conds}, {c: {} for c in conds}, 0
    for cid in ids:
        loaded = {c: read_source_case(src[c], rows_by_cond[c][cid], inv_desc) for c in conds}
        A, B = rows_by_cond[conds[0]][cid]["A"], rows_by_cond[conds[0]][cid]["B"]
        for c in conds:
            assert (rows_by_cond[c][cid]["A"], rows_by_cond[c][cid]["B"]) == (A, B), f"{cid}: A / B differ across conditions"
        desc_A, desc_B = pair_descriptions({c: loaded[c][3] for c in conds}, A, B, inv_desc, cid)
        for c in conds:
            src_prompt, note, src_spans, _ = loaded[c]
            row = rows_by_cond[c][cid]
            assert row["cond"] == c and row["expected"] == EXPECTED[c], f"{c}/{cid}: cond / expected mismatch in the source row"
            first, second = PAIR_ORDER[c]
            pair = [(A, desc_A), (B, desc_B)] if (first, second) == ("A", "B") else [(B, desc_B), (A, desc_A)]
            self_check(pair, note)
            prompt, cand_spans = build_prompt_with_instruction(pair, note, FC_INSTRUCTION)
            assert spans_from_prompt(prompt) == cand_spans
            m0 = note_start(prompt)
            assert prompt[m0:m0 + len(note)] == note
            delta = m0 - note_start(src_prompt)
            carried, n_sp = shift_channels(src_spans, src_prompt, prompt, delta, cid, c)
            n_spans_total += n_sp
            spans = {**cand_spans, **carried, NOTE_OFFSET_KEY: m0}
            pos = {code: j for j, (code, _) in enumerate(pair)}
            new = dict(row)
            new.update({"cond": c, "expected": EXPECTED[c], "n_candidates": 2, "pos_A": pos[A], "pos_B": pos[B],
                        "source_pos_A": row["pos_A"], "source_pos_B": row["pos_B"],
                        "prompt_sha256": sha16(prompt), "prompt_chars": len(prompt), "note_chars": len(note),
                        "source_prompt_sha256": row["prompt_sha256"], "source_prefix": source_prefix,
                        "fc_instruction_sha256": fc_sha,
                        "n_evidence_spans": len(carried["evidence"]) if "evidence" in carried else row.get("n_evidence_spans"),
                        "n_sham_spans": len(carried["sham"]) if "sham" in carried else row.get("n_sham_spans")})
            if "n_prompt_tokens" in new:                                   # the full-list prompt's count; not the FC prompt's
                new["source_n_prompt_tokens"] = new.pop("n_prompt_tokens")
            for k in ("n_evidence_spans", "n_sham_spans"):
                if k in row and row[k] is not None and new[k] is not None:
                    assert new[k] == row[k], f"{c}/{cid}: {k} changed under the shift ({row[k]} -> {new[k]})"
            out_rows[c].append(new)
            out_files[c][cid] = (prompt, spans, note)
    # ---- write
    if force:
        for p in list(dst.values()) + [build_path]:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    for c in conds:
        dst[c].mkdir(parents=True, exist_ok=False)
        for cid, (prompt, spans, note) in out_files[c].items():
            d = dst[c] / cid; d.mkdir()
            (d / "prompt.txt").write_text(prompt); (d / "note.txt").write_text(note)
            (d / "spans.json").write_text(json.dumps(spans))
        (dst[c] / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows[c]))
        (dst[c] / "inventory.json").write_text(inv_text)
    commit, dirty = git_commit()
    rec = {"source_prefix": source_prefix, "out_prefix": out_prefix, "data_root": str(data_root), "conds": list(conds),
           "n_cases": len(ids), "n_source_cases": len(mans[conds[0]]), "cases_filtered": case_ids is not None,
           "counts": {c: len(out_rows[c]) for c in conds}, "n_carried_spans": n_spans_total,
           "fc_instruction_sha256": fc_sha, "fc_instruction_chars": len(FC_INSTRUCTION),
           "inventory_sha256": sha256(inv_text), "n_inventory": len(inv_desc),
           "manifest_sha256": {c: sha256((dst[c] / "manifest.jsonl").read_text()) for c in conds},
           "builder": HERE.name, "git_commit": commit, "git_dirty": dirty, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    build_path.write_text(json.dumps(rec, indent=1) + "\n")
    rec["build_json"] = str(build_path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--source-prefix", default="ef_conf")
    ap.add_argument("--out-prefix", default="ef_confFC")
    ap.add_argument("--cases", default="", help="cases.jsonl: restrict to these case ids (default: every case in the source manifests)")
    ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild over an existing out-prefix set")
    args = ap.parse_args()
    case_ids = [c["case_id"] for c in load_cases(args.cases, args.ledger or None, args.accepted_only)] if args.cases else None
    rec = build_fc_sets(args.data_root, args.source_prefix, args.out_prefix, case_ids, args.force)
    print(f"ef_fc_build: {args.source_prefix} -> {args.out_prefix} under {args.data_root}: {rec['n_cases']} cases "
          f"(source {rec['n_source_cases']}{', filtered' if rec['cases_filtered'] else ''}); per condition "
          + ", ".join(f"{c} {n}" for c, n in rec["counts"].items()) + f"; {rec['n_carried_spans']} spans carried")
    print(f"fc_instruction sha256 {rec['fc_instruction_sha256']}; inventory sha256 {rec['inventory_sha256'][:16]} ({rec['n_inventory']} codes); "
          f"commit {rec['git_commit']}{' (dirty)' if rec['git_dirty'] else ''}")
    for c, h in rec["manifest_sha256"].items():
        print(f"  {set_dir(args.data_root, args.out_prefix, c)}/manifest.jsonl sha256 {h[:16]}")
    print(f"  {rec['build_json']}")


if __name__ == "__main__":
    main()
