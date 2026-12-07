"""Span-bucket tests (DT-000). Run: python tests/test_buckets.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.buckets import NOTE_WINDOW, OTHER, build_buckets, line_buckets, token_bucket
from mistill.prompts import HEADER, INSTRUCTION, NOTE_MARK, build_prompt

inv = [("N18.9", "Chronic kidney disease, unspecified"), ("I50.9", "Heart failure, unspecified"),
       ("E11.9", "Type 2 diabetes mellitus without complications")]
note = " ".join(f"w{i}" for i in range(100))                      # 100 words -> 4 note buckets
prompt, spans = build_prompt(inv, note)
trace = "First the kidney. Then N18.9 is right.\nSo the code is N18.9. " + "x" * 900 + ". done"
b = build_buckets(prompt, trace)
kinds = [x.kind for x in b]
assert kinds[:2] == ["other", "header"] and kinds.count("line") == 3
assert kinds.count("note") == -(-100 // NOTE_WINDOW) == 4
assert kinds.count("instr") == 1
# trace: 3 sentences + the 900-char run split into 3 (400/400/100) + "done"
assert kinds.count("trace") == 7, kinds.count("trace")
lb = line_buckets(b)
for code, (s, e) in spans["line"].items():
    assert (b[lb[code]].start, b[lb[code]].end) == (s, e)
full = prompt + trace
assert full[b[lb["I50.9"]].start:b[lb["I50.9"]].end] == "I50.9 — Heart failure, unspecified"
assert full[b[kinds.index("instr")].start:b[kinds.index("instr")].end] == INSTRUCTION
# non-overlapping and sorted
for x, y in zip(b[1:], b[2:]):
    assert x.end <= y.start, (x, y)
# token mapping with a fake character tokenizer over the full text
offs = [(i, i + 1) for i in range(len(full))]
tb = token_bucket(offs, b)
assert tb[0] == 1                                                 # first char of the header
assert tb[b[lb["N18.9"]].start] == lb["N18.9"] and tb[b[lb["N18.9"]].end - 1] == lb["N18.9"]
assert tb[b[lb["N18.9"]].end] == OTHER                            # the newline between lines
assert tb[len(prompt)] == kinds.index("trace")                    # first trace char -> trace:0
# a multi-char token straddling nothing: midpoint rule
assert token_bucket([(b[2].start, b[2].start + 4)], b) == [2]
# chat-template offset shifts every bucket but "other"
b2 = build_buckets(prompt, trace, prompt_offset=17)
assert b2[1].start == 17 and all(y.start == x.start + 17 for x, y in zip(b[1:], b2[1:]))
print("buckets OK:", len(b), "buckets;", {k: kinds.count(k) for k in set(kinds)})
