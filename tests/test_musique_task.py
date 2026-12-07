"""The MuSiQue adapter on synthetic public text with the toy tokenizers (PLAN/DT-004-ADAPTER-SPEC.md): prompt / spans round
trip, buckets, the label-free candidates, the trace-role candidates, P2 / P2C / NULL events under the token-trie rule, the
teacher's event spans (answer-mention region, prefix, S / N), a P2-only plan with the task's maps, the parser, the scorer,
degeneracy, the A / B classifier, the probe statistics, and the cross-tokenizer key subset property.
Run: python tests/test_musique_task.py   (CPU; torch for the target layer)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from _toktoys import CharTok, DigitTok                                   # noqa: E402
from mistill import targets as TG                                        # noqa: E402
from mistill.tasks import get_task                                       # noqa: E402
from mistill.tasks import musique as mq                                  # noqa: E402

T = get_task("musique")
EX = {"id": "2hop__1_2", "question": "When was the institute that owned The Collegian founded?", "answer": "1960", "answer_aliases": ["the year 1960"],
      "paragraphs": [{"idx": 0, "title": "The Collegian (Houston Baptist University)", "paragraph_text": "The Collegian is the student newspaper of Houston Baptist University in Houston, Texas. It was founded by students in 1963.", "is_supporting": True},
                     {"idx": 1, "title": "Rice University", "paragraph_text": "Rice University is a private research university in Houston. It was chartered in 1891 and opened in 1912.", "is_supporting": False},
                     {"idx": 2, "title": "Houston Baptist University", "paragraph_text": "Houston Baptist University was founded in 1960 by the Union Baptist Association. The campus covers 158 acres.", "is_supporting": True}]}
TRACE = ("<think>\nThe Collegian is owned by Houston Baptist University. The answer could be Rice University but that is a distractor. "
         "The answer might be 1963, for the newspaper itself, and the campus could be 158 acres. Houston Baptist University was founded in 1960, "
         "so the answer is 1960.\n</think>\nAnswer: 1960")
tok = CharTok()


def test_prompt_roundtrip_and_buckets():
    prompt, spans = T.build_prompt(EX)
    assert prompt.startswith(mq.HEADER) and "[1] Title: The Collegian (Houston Baptist University)" in prompt and "exactly one final line: `Answer: <short answer>`" in prompt and mq.PROMPT_VERSION == "v2"
    rec = T.spans_from_prompt(prompt)
    assert rec == spans, (rec, spans)
    for idx, (s, e) in spans["passage"].items():
        assert prompt[s:e].startswith(f"[{int(idx) + 1}] Title: ") and prompt[s:e].endswith(EX["paragraphs"][int(idx)]["paragraph_text"])
    qs, qe = spans["question"]; assert prompt[qs:qe] == EX["question"]
    i0, i1 = spans["instr"]; assert prompt[i0:i1] == mq.INSTRUCTION
    v1 = prompt[:i0] + mq.INSTRUCTIONS_BY_VERSION["v1"] + "\n"           # a stored v1 prompt (the first smoke) still parses
    assert mq.prompt_version_of(v1) == "v1" and mq.prompt_version_of(prompt) == "v2"
    s1 = T.spans_from_prompt(v1); assert s1["passage"] == spans["passage"] and s1["question"] == spans["question"] and v1[s1["instr"][0]:s1["instr"][1]] == mq.INSTRUCTIONS_BY_VERSION["v1"]
    b = T.build_buckets(prompt, TRACE)
    kinds = [x.kind for x in b]
    assert kinds[:2] == ["other", "header"] and "question" in kinds and "instr" in kinds and kinds.count("trace") >= 3
    assert sum(1 for x in b if x.kind == "passage") >= 3 and all(x.name.startswith("passage:") for x in b if x.kind == "passage")
    assert all(b[i].start < b[i + 1].start for i in range(1, len(b) - 1))


def test_candidates():
    cs = mq.passage_candidates(EX)
    surf = {c["surface"]: c for c in cs}
    assert "The Collegian (Houston Baptist University)" in surf and "The Collegian" in surf["The Collegian (Houston Baptist University)"]["aliases"]
    assert surf["Rice University"]["kind"] == "T" and "1960" in surf and surf["1960"]["kind"] == "D" and "158 acres" in surf
    assert "Union Baptist Association" in surf and surf["Union Baptist Association"]["kind"] == "E"
    assert not any(c["surface"] in ("It", "The") for c in cs)
    rc = mq.trace_candidates(TRACE)
    assert [c["surface"] for c in rc] == ["Rice University", "1963", "1960"], [c["surface"] for c in rc]   # "could be 158 acres" is a weak cue: not a candidate
    assert mq.weak_cue_count(TRACE) >= 1 and mq.is_abstention("Not mentioned in the passages") and not mq.is_abstention("1960")
    assert mq.cand_type({"surface": "1960", "kind": "R"}) == "date" and mq.cand_type({"surface": "Rice University", "kind": "T"}) == "entity" and mq.cand_type({"surface": "158 acres", "kind": "Q"}) == "quantity"
    assert mq.cand_type({"surface": "1940–1944", "kind": "R"}) == "date" and mq.cand_type({"surface": "mid-1960s", "kind": "A"}) == "date"
    # v1.3: one verb list; hedges stripped; content required; a thousands separator is not a clause break
    t3 = "<think>\nSo the answer should be Philip IV of France. The answer is probably the mid-1960s. The answer is the period. The answer is both. The answer would be 6,643 feet or 2,025 meters.\n</think>\nAnswer: x"
    assert [c["surface"] for c in mq.trace_candidates(t3)] == ["Philip IV of France", "mid-1960s", "6,643 feet"], [c["surface"] for c in mq.trace_candidates(t3)]
    assert mq.trace_candidates("the answer is that there is no information.") == [] and mq.trace_candidates("the answer is based on the passages") == []
    assert mq.question_type(EX["question"]) == "date" and mq.question_type("How many acres?") == "quantity" and mq.question_type("Who founded it?") == "entity"


def test_events_and_spans():
    cs = [dict(c, role="passage") for c in mq.passage_candidates(EX)]
    ev, su = T.extract_events(TRACE, tok, cs, EX, seed=0, example_id=EX["id"])
    assert su["answer"] == "1960" and su["answer_valid"] and su["answer_in_candidates"] and su["answer_in_passage_candidates"] and su["n_trace_candidates"] == 3
    assert su["final_line_found"] and su["prompt_version"] == "v2" and not su["abstained"] and su["n_weak_cues"] >= 1
    by = lambda k: [e for e in ev if e.kind == k]
    assert by("P2") and by("P2C") and by("NULL") and not [e for e in ev if e.kind == "P1"]
    codes = {e.code for e in by("P2")}
    assert codes <= {"Rice University", "1963", "1960"} and "1960" in codes, codes
    # the final Answer line is the primary site: P2 events of the answer there, in the answer line's token range
    a0, a1 = mq.final_answer_span(TRACE); assert TRACE[a0:a1] == "1960"
    offs = tok.encode(TRACE).offsets
    fin = [e for e in by("P2") if e.code == "1960" and e.site == "final"]
    assert fin and all(a0 - 2 <= offs[e.q + 1][0] < a1 for e in fin) and su["P2_final"] == len(fin)
    e0 = min(fin, key=lambda e: e.char_index)
    assert e0.char_index == 0 and e0.competitor_ids and e0.target_id not in e0.competitor_ids and e0.is_gold
    first = [e for e in by("P2") if e.code == "1960" and e.site == "trace"]
    assert first and min(offs[e.q + 1][0] for e in first) < a0        # the first reasoning mention stays as a secondary event
    c = by("P2C")
    # the user's negative case: "1960" vs "Rice University" is NOT a P2C contrast (different answer-role types)
    assert not any({e.code, e.sibling} == {"1960", "Rice University"} for e in c), [(e.code, e.sibling) for e in c]
    assert su["type_mismatch_pairs"] >= 1
    # the date-vs-date positive case: 1960 (final) vs the earlier trace-named 1963, at the first differing character
    cf = [e for e in c if e.code == "1960" and e.sibling == "1963" and e.site == "final"]
    assert len(cf) == 1 and cf[0].char_index == 3 and cf[0].S_positions and cf[0].N_positions and su["P2C_final"] == 1   # '196|0' vs '196|3'
    assert all(len(e.competitor_ids) == 1 for e in c)
    assert all(ev[i].q >= ev[i + 1].q for i in range(len(ev) - 1))
    # the final-line P2C is reserved: exhaust the per-pair cap with reasoning repeats and it still exists
    t2 = TRACE.replace("so the answer is 1960.", "so the answer is 1960. Again the answer is 1960, not 1963. Once more the answer is 1960 over 1963.")
    ev2, su2 = T.extract_events(t2, tok, cs, EX, seed=0, example_id=EX["id"])
    tr = [e for e in ev2 if e.kind == "P2C" and e.code == "1960" and e.sibling == "1963" and e.site == "trace"]
    fi = [e for e in ev2 if e.kind == "P2C" and e.code == "1960" and e.sibling == "1963" and e.site == "final"]
    assert len(tr) <= 2 and len(fi) == 1 and su2["P2C_final"] == 1
    prompt, _ = T.build_prompt(EX)
    offs = tok.encode(TRACE).offsets
    me = T.teacher_events(ev, offs, len(prompt), T.build_buckets(prompt, TRACE), prompt + TRACE, ctx=su)
    assert me and all(m.kind in ("P2", "P2C") for m in me)
    m0 = next(m for m in me if m.code == "1960" and m.kind == "P2" and m.char_index == 0 and m.anchor >= len(prompt) + a0)
    sp = T.spans_from_prompt(prompt)
    assert m0.spans["self_line"] == [tuple(sp["passage"]["2"])], m0.spans["self_line"]     # the passage that mentions 1960
    assert m0.spans["prefix"] == [] and m0.spans["region"] == m0.spans["self_line"]
    m1 = next(m for m in me if m.code == "1960" and m.kind == "P2" and m.char_index == 2 and m.anchor >= len(prompt) + a0)
    assert m1.spans["prefix"] == [(m1.anchor - 2, m1.anchor)] and (prompt + TRACE)[m1.anchor - 2:m1.anchor] == "19"
    mc = next(m for m in me if m.kind == "P2C" and m.code == "1960")
    assert mc.spans["sibling_lines"] == [tuple(sp["passage"]["0"])] and mc.spans["N"]      # 1963 is mentioned in passage 0
    # a P2-only plan with the task's maps
    full = prompt + TRACE
    coff = tok.encode(full).offsets; lo = len(tok.encode(prompt).ids)
    plan = TG.build_plan(me, coff, text=full, window=8, lo=lo, phases=T.spec.loss_phases, phase_of=T.spec.phase_of, pool_of=T.spec.pool_of)
    assert set(plan.rows) == {"P2"} and plan.rows["P2"] and {r.pool for r in plan.rows["P2"]} <= {"P2", "P2C"} and all(r.is_event for r in plan.rows["P2"])


def test_cross_tokenizer_subset():
    cs = [dict(c, role="passage") for c in mq.passage_candidates(EX)]
    prompt, _ = T.build_prompt(EX)
    keys, p2c = {}, {}
    for name, tk in (("char", CharTok()), ("digit", DigitTok())):
        ev, su = T.extract_events(TRACE, tk, cs, EX, seed=0, example_id=EX["id"])
        me = T.teacher_events(ev, tk.encode(TRACE).offsets, len(prompt), T.build_buckets(prompt, TRACE), prompt + TRACE, ctx=su)
        keys[name] = {(m.kind, m.code, m.mention_index, m.anchor) for m in me if m.kind == "P2"}
        p2c[name] = [e for e in ev if e.kind == "P2C" and e.code == "1960" and e.site == "final"]
    # P2: the digit-merging tokenizer decides at fewer characters (a subset of the character tokenizer's anchors)
    assert keys["digit"] and keys["digit"] <= keys["char"] and len(keys["char"]) > len(keys["digit"])
    # P2C: both find the final-line 1960-vs-1963 contrast once; the divergence CHARACTER differs by tokenizer (the '0' of
    # '1960' vs the whole '1960' token), which is the unpaired case mech.pair_events drops rather than relocates
    assert len(p2c["char"]) == 1 and len(p2c["digit"]) == 1 and p2c["char"][0].char_index == 3 and p2c["digit"][0].char_index == 0


def test_parser_scorer_misc():
    assert T.parse_answer(TRACE, None) == ("1960", True) and mq.final_answer_span("Answer: \"HBU\".")[0] == len("Answer: \"")
    assert T.parse_answer("<think>\nunfinished", None) == ("", False) and T.parse_answer(TRACE, None, truncated=True) == ("", False)
    assert T.parse_answer("</think>\n**Answer:** Houston.", None) == ("Houston", True) and T.parse_answer("Answer: \"HBU\"", None) == ("HBU", True)
    assert T.parse_answer("</think>\nno line", None) == ("", False)
    assert T.score_example("1960", {"answer": "1960", "aliases": []}) == {"em": 1, "f1": 1.0}
    assert T.score_example("in 1960", {"answer": "1960", "aliases": ["the year 1960"]})["em"] == 0
    agg = T.aggregate([{"pred": "1960", "gold": {"answer": "1960", "aliases": []}, "answer_valid": True, "hit_cap": False, "n_gen_tokens": 10},
                       {"pred": "x", "gold": {"answer": "1960", "aliases": []}, "answer_valid": False, "hit_cap": True, "n_gen_tokens": 20}])
    assert agg["n"] == 2 and agg["answer_f1"] == 0.5 and agg["answer_em"] == 0.5 and agg["answer_valid_rate"] == 0.5 and agg["hit_cap_rate"] == 0.5
    assert mq.degenerate("a " * 40, 10, 100) and not mq.degenerate("1960", 10, 100) and mq.degenerate("1960", 100, 100)
    assert T.classify_ab("Houston Baptist University", ["Houston Baptist University"], ["Rice University"]) == "A_only"
    assert T.classify_ab("rice university.", ["HBU"], ["Rice University"]) == "B_only" and T.classify_ab("", ["x"], ["y"]) == "neither" and T.classify_ab("the", ["a"], ["y"]) == "neither"
    st = T.probe_stats("\nAnswer: 1960", "answer"); assert st["has_answer"] and st["answer_words"] == 1
    assert T.probe_summary([{"n_new": 4, **st}])["probe_has_answer"] == 1.0
    assert T.valid_set("/nonexistent") is None and T.spec.loss_phases == ("P2",) and not T.spec.has_locus


EX_W = {"id": "2hop__9_9", "question": "Who was president of the United States immediately following the conflict Carlo Orelli was part of?",
        "answer": "Thomas Woodrow Wilson", "answer_aliases": ["Woodrow Wilson"],
        "paragraphs": [{"idx": 0, "title": "Woodrow Wilson", "paragraph_text": "Thomas Woodrow Wilson served as the 28th President of the United States from 1913 to 1921. Warren Harding followed him.", "is_supporting": True},
                       {"idx": 1, "title": "Carlo Orelli", "paragraph_text": "Carlo Orelli was the last surviving Italian World War I veteran.", "is_supporting": True}]}


def test_v14_rules():
    """Adapter v1.4 (after the two AI drafts of the v1.3 event audit): same referent, abstention, complete conjunctions, filters."""
    same = [("Wilson", "Woodrow Wilson"), ("1940-1944", "1940–1944"), ("1940 to 1944", "1940–1944"), ("1620", "September 6, 1620"),
            ("1960s", "mid-1960s"), ("World War I", "World War I and World War II"), ("113 °F", "113 °F (45 °C)"),
            ("Bibliothèque nationale et universitaire", "Bibliothèque nationale et universitaire (BNU) in Strasbourg"),
            ("December to April", "between December and April"), ("the North Carolina General Assembly", "North Carolina General Assembly"),
            ("Ss Leonard & Mary church", "church of Ss Leonard & Mary"), ("Donald Trump", "Trump"),
            ("Bibliothèque nationale et universitaire (BNU) in Strasbourg", "Bibliothèque nationale et universitaire in Strasbourg")]
    for a, b in same:
        assert mq.same_referent(a, b) and mq.same_referent(b, a), (a, b)
    differ = [("World War I", "World War II"), ("Rachel Jackson", "Emily Donelson"), ("French Protestant Church of London", "church in New Rochelle"),
              ("1960", "1963"), ("Woodrow Wilson", "Warren Harding"), ("Iván Duque", "Juan Manuel Santos"), ("", "x")]
    for a, b in differ:
        assert not mq.same_referent(a, b), (a, b)
    for s in ("No information provided.", "There is no information provided about libraries in Haiti in the given passages.",
              "The passage does not specify when fall weather starts in North Carolina.",
              "Covies is not a country; it is an Irish web series, and no temperature records are mentioned in the passage.",
              "Not mentioned in the passages"):
        assert mq.is_abstention(s), s
    for s in ("1960", "World War I and World War II", "Perryville, Tennessee", "Rachel Jackson", "No Doubt"):
        assert not mq.is_abstention(s), s
    tc = lambda s: [c["surface"] for c in mq.trace_candidates(s)]
    assert tc("So the answer is both World War I and World War II. However") == ["World War I and World War II"], tc("So the answer is both World War I and World War II. However")
    assert tc("So the answer should be between December and April, which is wet.") == ["December and April"]
    assert tc("Alternatively, the answer might be the Western Front in WWI and Normandy in WWII. But no.") == ["Western Front in WWI and Normandy in WWII"]
    assert tc("the answer is Rice University and that is a distractor.") == ["Rice University"]                  # "and" + lower case still cuts
    assert tc('So the answer is "Who is the child of the person who defeated the British"') == [] and tc("the answer is [7] says so") == []
    assert tc("the answer is passage 3") == [] and tc("so the answer is 7.") == ["7"]
    for s in ("the answer is that Wilson was the president during the war.", "So the answer is there was no king of Cameroon in 1306.",
              "So the answer is looking for the child of Andrew Jackson.", "the answer is president of Colombia.", "the answer is based on WWI.",
              "the answer is the church in New Rochelle."):                                    # clauses / lower-case descriptions (the last is a known loss)
        assert tc(s) == [], (s, tc(s))
    assert tc("So the answer is the mid-1960s.") == ["mid-1960s"] and tc("the answer would be Donald Trump or Joe Biden.") == ["Donald Trump"]
    assert tc("So the answer might be Warren G. Harding, who took office in 1921.") == ["Warren G. Harding"], tc("So the answer might be Warren G. Harding, who took office in 1921.")
    assert tc("Since the answer is Cameroon didn't exist then") == [] and tc("the answer is France (Cameroon was a colony") == []
    assert tc("So the answer is World War I. Alternatively, it is both.") == ["World War I"] and tc("the answer is Harry S. Truman.") == ["Harry S. Truman"]
    # same referent: "Wilson" named in the trace, "Woodrow Wilson" on the final line -> P2 at the final line, no P2C between them
    tr = "<think>\nThe veteran fought in World War I. So the answer is Wilson, as he was president then.\n</think>\nAnswer: Woodrow Wilson"
    cs = [dict(c, role="passage") for c in mq.passage_candidates(EX_W)]
    ev, su = T.extract_events(tr, tok, cs, EX_W, seed=0, example_id=EX_W["id"])
    assert su["adapter"] == "v1.4" and su["same_referent_pairs"] >= 1 and su["mechanism_excluded"] == "", su
    assert not any(e.kind == "P2C" and {e.code, e.sibling} == {"Woodrow Wilson", "Wilson"} for e in ev), [(e.code, e.sibling) for e in ev if e.kind == "P2C"]
    assert any(e.kind == "P2" and e.code == "Woodrow Wilson" and e.site == "final" for e in ev)
    # a genuine alternative survives: Warren Harding named, then Woodrow Wilson emitted
    tr2 = "<think>\nSo the answer is Warren Harding, who followed him. No, the war ended in 1918 under Wilson.\n</think>\nAnswer: Woodrow Wilson"
    ev2, su2 = T.extract_events(tr2, tok, cs, EX_W, seed=0, example_id=EX_W["id"])
    assert any(e.kind == "P2C" and e.code == "Woodrow Wilson" and e.sibling == "Warren Harding" and e.site == "final" for e in ev2), [(e.code, e.sibling, e.site) for e in ev2 if e.kind == "P2C"]
    # abstention: the trace contributes no mechanism events at all, and says why
    tr3 = "<think>\nThe passages do not say.\n</think>\nAnswer: No information provided."
    ev3, su3 = T.extract_events(tr3, tok, cs, EX_W, seed=0, example_id=EX_W["id"])
    assert ev3 == [] and su3["abstained"] and su3["mechanism_excluded"] == "abstention" and su3["answer_valid"], (ev3[:3], su3)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
