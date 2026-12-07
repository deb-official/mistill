"""Span buckets: the tokenizer-invariant coordinate system for pooled-attention targets (DT-000).

The teacher and a cross-family student tokenise the same text differently, so an attention
distribution over *tokens* cannot be compared across them. It can over *character spans*: a
bucket is a span of the full sequence text [prompt ; trace], and a token's attention mass is
added to the bucket that contains its span. Both models then produce a distribution over the
same buckets, and the KL between them is well defined.

Buckets, in order of appearance in the text:
    header       the candidate-block header
    line:<code>  one bucket per candidate line (code + description) -- the read side's
                 blk_* categories are these buckets grouped relative to an event
    note:<i>     the note, in windows of NOTE_WINDOW words (MIMIC notes carry no sentence
                 punctuation, so fixed windows replace sentences)
    instr        the instruction
    trace:<i>    the reasoning trace, split at sentence boundaries ('. ', newlines) and
                 capped at TRACE_MAX_CHARS
    other        anything else (chat-template tokens, the sink at position 0)

`token_bucket(offsets, buckets)` maps each token (by its character offsets in the same text)
to a bucket index, so pooled attention is one scatter-add. Everything is pure Python; no
model, no tokenizer.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from .prompts import HEADER, INSTRUCTION, NOTE_MARK, spans_from_prompt

NOTE_WINDOW = 32            # words per note bucket
TRACE_MAX_CHARS = 400       # a trace bucket is split when longer than this
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
OTHER = 0                   # bucket index reserved for unassigned tokens


@dataclass
class Bucket:
    name: str
    kind: str                # header | line | note | instr | trace | other
    start: int               # char offsets in the full text [prompt ; trace]
    end: int
    code: str = ""           # for kind == line


def _windows(text, start, kind, size):
    """Fixed-size word windows of `text` (absolute offsets from `start`)."""
    out, i, n = [], 0, 0
    words = list(re.finditer(r"\S+", text))
    for w0 in range(0, len(words), size):
        ws = words[w0:w0 + size]
        out.append(Bucket(f"{kind}:{n}", kind, start + ws[0].start(), start + ws[-1].end()))
        n += 1
    return out


def _sentences(text, start, kind):
    out, pos, n = [], 0, 0
    for m in list(_SENT.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        seg = text[pos:end]
        if seg.strip():
            s0 = pos + (len(seg) - len(seg.lstrip()))
            s1 = end - (len(seg) - len(seg.rstrip()))
            # cap long segments
            for c0 in range(s0, s1, TRACE_MAX_CHARS):
                out.append(Bucket(f"{kind}:{n}", kind, start + c0, start + min(c0 + TRACE_MAX_CHARS, s1)))
                n += 1
        pos = m.end() if m else end
    return out


def build_buckets(prompt: str, trace: str, prompt_offset: int = 0):
    """Buckets over the text [prompt ; trace]. `prompt_offset` shifts every span (use it when
    the prompt is wrapped in a chat template and offsets are measured in the wrapped text)."""
    spans = spans_from_prompt(prompt)
    b = [Bucket("other", "other", -1, -1), Bucket("header", "header", 0, len(HEADER))]
    for code, (s, e) in sorted(spans["line"].items(), key=lambda kv: kv[1][0]):
        b.append(Bucket(f"line:{code}", "line", s, e, code))
    note_c0 = prompt.index(NOTE_MARK) + len(NOTE_MARK)
    instr_c0 = prompt.rindex(INSTRUCTION)
    b += _windows(prompt[note_c0:instr_c0], note_c0, "note", NOTE_WINDOW)
    b.append(Bucket("instr", "instr", instr_c0, instr_c0 + len(INSTRUCTION)))
    b += _sentences(trace, len(prompt), "trace")
    if prompt_offset:
        for x in b[1:]:
            x.start += prompt_offset; x.end += prompt_offset
    return b


def token_bucket(offsets, buckets):
    """Bucket index per token (0 = other). A token belongs to the bucket that contains the
    midpoint of its span; buckets are non-overlapping and sorted."""
    starts = [x.start for x in buckets[1:]]
    out = []
    for a, e in offsets:
        if e <= a:
            out.append(OTHER); continue
        mid = (a + e - 1) // 2 if e - a > 1 else a
        i = bisect.bisect_right(starts, mid) - 1
        if i >= 0 and buckets[i + 1].start <= mid < buckets[i + 1].end:
            out.append(i + 1)
        else:
            out.append(OTHER)
    return out


def line_buckets(buckets):
    """code -> bucket index, for grouping line buckets relative to an event."""
    return {x.code: i for i, x in enumerate(buckets) if x.kind == "line"}
