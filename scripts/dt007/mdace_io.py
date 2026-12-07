"""DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7): the MDACE side of the Stage B / D1 instruments on the clinical (`icd`) task -- the
training prompt's regions, the gold evidence offsets, the site tag. Pure functions (tests/test_dt007_e.py); no text is printed.

The ICD prompt (`mistill.prompts.build_prompt`): HEADER + one `code — description` line per shortlist code + NOTE_MARK + the note +
"\\n\\n" + INSTRUCTION + "\\n". `regions` gives Stage B's category spans in prompt coordinates: `doc` = the note, `instr` = the
instruction, `line` = each code's line (prompts.spans_from_prompt). Evidence offsets (`evidence.json`, scripts/dt007/mdace_build.py)
index note.txt, which build_mimic_shortlist_set.py carries into the prompt verbatim (the passes check it per input)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.events import encode_with_offsets                            # noqa: E402
from mistill.prompts import INSTRUCTION, NOTE_MARK, spans_from_prompt     # noqa: E402

THINK_CLOSE = "</think>"


def regions(prompt):
    """{'doc': [d0, d1], 'instr': [i0, i1], 'line': {code: [s, e]}} in prompt coordinates."""
    d0 = prompt.index(NOTE_MARK) + len(NOTE_MARK)
    i0 = prompt.rindex(INSTRUCTION)
    d1 = i0 - 2
    assert prompt[d1:i0] == "\n\n" and d0 <= d1, "the prompt is not the training layout (note, blank line, instruction)"
    return {"doc": [d0, d1], "instr": [i0, i0 + len(INSTRUCTION)], "line": spans_from_prompt(prompt)["line"]}


def load_evidence(data_dir):
    """{example_id: {CODE: [(a, b)]}} -- offsets into the example's note.txt."""
    raw = json.loads((Path(data_dir) / "evidence.json").read_text())
    return {ex: {c: [tuple(ab) for ab in v] for c, v in cs.items()} for ex, cs in raw.items()}


def tag_sites(events, trace, tok):
    """The CodiEsp adapter's site rule, verbatim (src/mistill/tasks/codiesp.py extract_events): an event is 'final' when its code
    starts at or after the end of the LAST </think>, else 'trace'; NULL events keep ''. The ICD extractor leaves every site ''."""
    ids, offsets = encode_with_offsets(tok, trace)
    cut = trace.rindex(THINK_CLOSE) + len(THINK_CLOSE) if THINK_CLOSE in trace else len(trace)
    for e in events:
        if e.kind == "NULL":
            continue
        q1 = e.q + 1
        pos = offsets[q1][0] if q1 < len(offsets) else offsets[e.q][1]
        e.site = "final" if pos >= cut else "trace"
    return events


def mapping(prompt, note, code_spans, reg):
    """Stage B's mapping check: the prompt's document equals the note, and every span's characters match."""
    d0, d1 = reg["doc"]
    n_spans = sum(len(v) for v in code_spans.values())
    n_ok = sum(prompt[d0 + a:d0 + b] == note[a:b] for v in code_spans.values() for a, b in v)
    return {"doc_equal": prompt[d0:d1] == note, "n_spans": n_spans, "n_ok": n_ok}
