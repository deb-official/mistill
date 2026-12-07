"""Prompt construction shared by every MIMIC arm.

Single source of truth on purpose. The full-inventory arm and the retrieved-shortlist
arm differ ONLY in which candidates they carry; if the instruction text or the layout
drifted between them, the comparison between arms would be uninterpretable.

Kept free of the ICD description dependency so it imports on the cluster, where only
inference runs.
"""

INSTRUCTION = (
    "You are an expert clinical coder. Assign ICD-10-CM diagnosis codes to the "
    "discharge summary below.\n\n"
    "The complete set of assignable codes is listed above. Work through it: first "
    "narrow to the clinically plausible region, then decide among the specific "
    "codes in that region.\n\n"
    "Return your final answer as a JSON list of code strings, e.g. [\"I50.9\", \"E11.9\"]."
)

NOTE_MARK = "\n\nDISCHARGE SUMMARY\n\n"


HEADER = "ASSIGNABLE ICD-10-CM DIAGNOSIS CODES\n\n"
SEP = " — "


def build_prompt(inventory, note):
    """Assemble the prompt and record where each candidate sits in it.

    Inventory first so the shared prefix is KV-cacheable across traces. Returns
    (prompt, spans) where spans has three channels per code -- the runner converts
    these to token indices via the tokenizer's offset mapping, so label positions are
    never recovered by string search.

    THREE channels, because the choice matters more than it looks. DIAG-001 measured
    where attention over the candidate block actually goes:

        code tokens         2.9% of head attention mass
        description tokens 30.8%

    which is the behaviour you would want: the semantics are in "Congestive heart
    failure, unspecified", not in the arbitrary string "I50.9". Earlier runs recorded
    only the code span, so every gold_lift, contrast, and kurtosis number in TR-005a,
    TR-005b, and the 32B canary was computed over the near-empty channel. Both are kept
    so the contrast between them can be reported rather than silently chosen.
    """
    parts, code_s, desc_s, line_s = [HEADER], {}, {}, {}
    pos = len(HEADER)
    for code, description in inventory:
        line = f"{code}{SEP}{description}\n"
        code_s[code] = [pos, pos + len(code)]
        desc_s[code] = [pos + len(code) + len(SEP), pos + len(line) - 1]
        line_s[code] = [pos, pos + len(line) - 1]
        parts.append(line)
        pos += len(line)
    parts.append(f"{NOTE_MARK}{note}\n\n{INSTRUCTION}\n")
    return "".join(parts), {"code": code_s, "desc": desc_s, "line": line_s}


def spans_from_prompt(prompt):
    """Recover all three span channels by parsing a prompt that is already built.

    Lets existing runs be re-scored on the description channel without rebuilding their
    inputs or regenerating a single token -- the prompts on disk already contain the
    descriptions, only the recorded spans pointed at the wrong part of the line.
    """
    assert prompt.startswith(HEADER), "prompt does not start with the expected header"
    block = prompt[len(HEADER):prompt.index(NOTE_MARK)]
    code_s, desc_s, line_s = {}, {}, {}
    pos = len(HEADER)
    for line in block.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        if SEP in stripped:
            code, description = stripped.split(SEP, 1)
            code_s[code] = [pos, pos + len(code)]
            desc_s[code] = [pos + len(code) + len(SEP), pos + len(stripped)]
            line_s[code] = [pos, pos + len(stripped)]
        pos += len(line)
    return {"code": code_s, "desc": desc_s, "line": line_s}
