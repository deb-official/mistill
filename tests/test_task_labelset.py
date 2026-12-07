"""The label-set adapter (DT-005 screen: eurlex / wikiseealso) on synthetic text with the toy tokenizers: prompt / spans round
trip, buckets, the final-list parser, the naming forms, P2 within and at the end of an item, P2C under the taxonomy rule (EURLEX)
and the co-mention rule (Wikipedia), the prefix-pair end-of-item decision, the scorer and the aggregate.
Run: python tests/test_task_labelset.py   (CPU)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from _toktoys import CharTok                                             # noqa: E402
from mistill.tasks import labelset as LS                                 # noqa: E402

E, W, E2, W2 = LS.EURLEX, LS.WIKI, LS.EURLEX_V2, LS.WIKI_V2
tok = CharTok()
CANDS = [{"surface": "milk", "id": "10", "broader": ["1"], "mt": "a"}, {"surface": "milk product", "id": "1", "broader": ["0"], "mt": "a"},
         {"surface": "cream", "id": "11", "broader": ["1"], "mt": "a"}, {"surface": "butter", "id": "12", "broader": ["1"], "mt": "a"},
         {"surface": "target price", "id": "20", "broader": ["2"], "mt": "b"}, {"surface": "tariff", "id": "30", "broader": ["3"], "mt": "c"}]
DOC = "Council Regulation fixing the target price for milk and the intervention prices for butter."


def trace(final, reasoning):
    return "<think>\n" + reasoning + "\n</think>\n\nFinal concepts:\n" + "".join(f"- {x}\n" for x in final)


def test_prompt_roundtrip_and_buckets():
    p, sp = E.build_prompt({"candidates": [c["surface"] for c in CANDS], "document": DOC})
    assert p.startswith("CANDIDATE EUROVOC CONCEPTS\n\n- butter\n- cream\n- milk\n- milk product\n")
    assert p.rstrip().endswith(E.instruction) and E.prompt_version_of(p) == "v1"
    assert E.spans_from_prompt(p) == sp
    for c, (s, e) in sp["cand"].items():
        assert p[s:e] == c
    assert p[sp["doc"][0]:sp["doc"][1]] == DOC
    b = E.build_buckets(p, "<think>\nA. B.\n</think>")
    assert sum(x.kind == "line" for x in b) == len(CANDS) and any(x.kind == "note" for x in b)


def test_parser_and_scorer():
    t = trace(["milk", "target price"], "x")
    pred, ok = E.parse_answer(t)
    assert ok and pred == ["milk", "target price"]
    assert E.parse_answer("<think>\nunclosed")[1] is False
    assert E.parse_answer(t.replace("Final concepts:", "**Final concepts:**"))[0] == pred
    assert E.parse_answer("<think>\nx\n</think>\nFinal concepts: none\n") == ([], True)
    s = E.score_example(["Milk", "tariff"], {"titles": ["milk", "butter"]})
    assert s["tp"] == 1 and abs(s["precision"] - 0.5) < 1e-9 and abs(s["recall"] - 0.5) < 1e-9
    agg = E.aggregate([{"pred": ["milk"], "gold": ["milk", "butter"], "answer_valid": True}, {"pred": ["cream"], "gold": ["butter"], "answer_valid": False}])
    assert agg["n"] == 2 and abs(agg["micro_recall"] - 1 / 3) < 1e-9 and agg["answer_valid_rate"] == 0.5


def test_namings_forms():
    r = "The act is about 'milk'. The price of cream rises.\n- butter\nAlso **target price** applies."
    forms = {E_cands["surface"]: f for (_, _, ci, f) in E.namings(r, CANDS) for E_cands in [CANDS[ci]]}
    assert forms == {"milk": "quoted", "cream": "bare", "butter": "list", "target price": "quoted"}


def test_events_taxonomy_rule():
    # cream (sibling of milk: shared broader '1') named and rejected -> P2C at milk vs cream; tariff named, unrelated -> rule fail;
    # butter emitted -> not rejected; 'milk product' (broader of milk) named and rejected -> prefix pair: milk ends, milk product continues
    r = "Candidates: 'milk', 'cream', 'tariff' and 'milk product'. Not 'cream'. I keep 'butter'."
    t = trace(["milk", "butter"], r)
    ev, s = E.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk", "butter"]})
    p2c = [e for e in ev if e.kind == "P2C"]
    sib = {(e.code, e.sibling) for e in p2c}
    assert ("milk", "cream") in sib and ("milk", "milk product") in sib and ("butter", "cream") in sib and not any(x[1] == "tariff" for x in sib), sib
    assert s["final_found"] and s["n_matched"] == 2 and s["n_bad_tokenization"] == 0 and s["p2c_rule_fail"] >= 1
    ids = tok.encode(t).ids
    e_pre = next(e for e in p2c if e.code == "milk" and e.sibling == "milk product")
    assert t[tok.encode(t).offsets[e_pre.q][0]:tok.encode(t).offsets[e_pre.q][1]] == "k"     # the input token is the last char of 'milk'
    assert e_pre.target_id == ids[e_pre.q + 1] == ord("\n") and e_pre.competitor_ids == [ord(" ")]   # stop vs ' product'
    e_cr = next(e for e in p2c if e.code == "milk" and e.sibling == "cream")
    assert e_cr.target_id == ord("m") and e_cr.competitor_ids == [ord("c")] and e_cr.site == "final"
    p2 = [e for e in ev if e.kind == "P2"]
    assert any(e.code == "milk" and e.char_index == 4 for e in p2)                          # end-of-item P2 against 'milk product'
    assert all(e.site == "final" for e in p2 + p2c)
    pairs = {(x["code"], x["sibling"]): x["rel"] for x in s["p2c_pairs"]}
    assert pairs[("milk", "cream")] == "sibling" and pairs[("milk", "milk product")] == "broader"


def test_trace_site_first_namings():
    # first namings in the reasoning: milk, cream, tariff, milk product, butter. Trace P2C: cream vs milk (siblings), milk product vs
    # milk (narrower -> a prefix pair: no in-prose decision, skipped), milk product vs cream (narrower), butter vs milk / cream (siblings),
    # butter vs milk product (broader); tariff relates to nothing. The final-site events are the same as eurlex's.
    r = "Candidates: 'milk', 'cream', 'tariff' and 'milk product'. Not 'cream'. I keep 'butter'."
    t = trace(["milk", "butter"], r)
    T = LS.EURLEX_T
    ev, s = T.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk", "butter"]})
    ev0, _ = E.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk", "butter"]})
    fin = [(e.kind, e.q, e.code, e.sibling) for e in ev if e.site == "final"]
    assert sorted(fin) == sorted((e.kind, e.q, e.code, e.sibling) for e in ev0 if e.site == "final")
    tr = {(e.code, e.sibling) for e in ev if e.kind == "P2C" and e.site == "trace"}
    assert tr == {("cream", "milk"), ("milk product", "cream"), ("butter", "milk"), ("butter", "cream"), ("butter", "milk product")}, tr
    first_cream = t.index("'cream'") + 1
    e = next(e for e in ev if e.kind == "P2C" and e.site == "trace" and e.code == "cream" and e.sibling == "milk")
    assert tok.encode(t).offsets[e.q + 1][0] == first_cream and e.target_id == ord("c") and e.competitor_ids == [ord("m")]
    assert s["P2C_trace"] == 5 and s["trace_bad_tokenization"] == 0 and s["P2_trace"] > 0 and T.cfg.name == "eurlex_t", s


def test_trace_only_keeps_trace_and_null():
    # capitalised surfaces: the toy tokenizer then gives distinct first tokens, which the NULL baseline needs (as in the NULL test)
    cands = [{"surface": "Milk", "id": "10", "broader": ["1"], "mt": "a"}, {"surface": "Cream", "id": "11", "broader": ["1"], "mt": "a"},
             {"surface": "Butter", "id": "12", "broader": ["1"], "mt": "a"}]
    r = "Some long reasoning text without any candidate in it at all. " * 6 + "Candidates: 'Milk', 'Cream'. I keep 'Butter'."
    t = trace(["Milk", "Butter"], r)
    ev_t, _ = LS.EURLEX_T.extract_events(t, tok, [dict(c) for c in cands], {"titles": ["Milk", "Butter"]})
    ev_o, s = LS.EURLEX_TO.extract_events(t, tok, [dict(c) for c in cands], {"titles": ["Milk", "Butter"]})
    keep = sorted((e.kind, e.q, e.code, e.sibling) for e in ev_t if e.kind == "NULL" or e.site == "trace")
    assert sorted((e.kind, e.q, e.code, e.sibling) for e in ev_o) == keep and keep and not any(e.site == "final" for e in ev_o)
    assert any(e.kind == "NULL" for e in ev_o) and any(e.kind == "P2C" for e in ev_o), s


def test_r1_punctuation_inside_the_closing_quote():
    # eurlex_to reads 'cream.' and **butter,** (punctuation inside the closing quote) as bare, so cream's first naming falls on the
    # later 'cream' and butter is never named; eurlex_to_r1 reads both as namings (the A1 audit's one failure rule, record §4.9 (g))
    r = "First 'milk' is central. Then 'cream.' is possible. Later 'cream' again, and **butter,** too."
    t = trace(["milk"], r)
    assert [f for (_, _, _, f) in LS.EURLEX_TO.namings(r, CANDS)] == ["quoted", "bare", "quoted", "bare"]
    forms = [(CANDS[ci]["surface"], f) for (_, _, ci, f) in LS.EURLEX_TO_R1.namings(r, CANDS)]
    assert forms == [("milk", "quoted"), ("cream", "quoted"), ("cream", "quoted"), ("butter", "quoted")], forms
    ev0, _ = LS.EURLEX_TO.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk"]})
    ev1, s1 = LS.EURLEX_TO_R1.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk"]})
    p0 = {(e.code, e.sibling): e for e in ev0 if e.kind == "P2C"}
    p1 = {(e.code, e.sibling): e for e in ev1 if e.kind == "P2C"}
    assert set(p0) == {("cream", "milk")} and set(p1) == {("cream", "milk"), ("butter", "milk"), ("butter", "cream")}, (set(p0), set(p1))
    off = tok.encode(t).offsets
    assert off[p0[("cream", "milk")].q + 1][0] == t.index("'cream'") + 1          # eurlex_to: the later, unpunctuated naming
    assert off[p1[("cream", "milk")].q + 1][0] == t.index("'cream.'") + 1         # r1: the first naming
    assert s1["adapter"] == "ls-v1+trace-only+r1" and not any(e.site == "final" for e in ev1)
    assert [f for (_, _, _, f) in LS.EURLEX_TO_R1.namings("the 'milk. product' and 'milk'", CANDS)] == ["bare", "quoted"]   # only a closing run


def test_events_comention_rule():
    cands = [{"surface": "Epitope binning"}, {"surface": "Mimotope"}, {"surface": "Linear epitope"}, {"surface": "Intron"}]
    r = "Consider 'Mimotope' versus 'Linear epitope'. Separately, 'Intron' is unrelated."
    t = trace(["Mimotope"], r).replace("Final concepts:", "Final titles:")
    ev, s = W.extract_events(t, tok, cands, ["Mimotope"])
    sib = {e.sibling for e in ev if e.kind == "P2C"}
    assert sib == {"Linear epitope"}, sib                                                     # Intron is named in another sentence
    assert s["p2c_rule"] == "comention" and s["p2c_rule_fail"] == 1


def test_null_events_in_reasoning_only():
    cands = [{"surface": "Epitope binning"}, {"surface": "Mimotope"}, {"surface": "Linear epitope"}]
    r = "Some long reasoning text without any candidate in it at all. " * 6 + "Then 'Mimotope'."
    t = trace(["Mimotope"], r).replace("Final concepts:", "Final titles:")
    ev, s = W.extract_events(t, tok, cands, ["Mimotope"])
    nulls = [e for e in ev if e.kind == "NULL"]
    cut = t.index("</think>")
    assert nulls and all(tok.encode(t).offsets[e.q][0] < cut for e in nulls)


def test_case_mismatch_and_unmatched_items():
    t = trace(["Milk", "cheese"], "'milk'")
    ev, s = E.extract_events(t, tok, [dict(c) for c in CANDS], ["milk"])
    assert s["n_case_mismatch"] == 1 and s["n_unmatched"] == 1 and s["P2"] == 0 and s["P2C"] == 0


def test_v2_prompt_roundtrip():
    p, sp = E2.build_prompt({"candidates": [c["surface"] for c in CANDS], "document": DOC})
    assert "about five concepts" in p and E2.prompt_version_of(p) == "v2" and E2.spans_from_prompt(p) == sp
    p1, _ = E2.build_prompt({"candidates": [c["surface"] for c in CANDS], "document": DOC, "prompt_version": "v1"})
    assert E2.prompt_version_of(p1) == "v1" and "about five" not in p1


def test_v2_requires_cued_comention():
    # cream: sibling of milk, named and rejected in a sentence WITH milk and a contrast marker -> P2C;
    # butter-rejected... (butter is emitted); 'milk product' (broader of milk) named only in another, uncued sentence -> no P2C
    r = "I keep 'milk' rather than 'cream' here. Also 'milk product' is listed."
    t = trace(["milk", "butter"], r)
    ev, s = E2.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk"]})
    sib = {(e.code, e.sibling) for e in ev if e.kind == "P2C"}
    assert sib == {("milk", "cream")}, sib
    ev1, _ = E.extract_events(t, tok, [dict(c) for c in CANDS], {"titles": ["milk"]})       # ls-v1 keeps every taxonomy pair
    assert ("milk", "milk product") in {(e.code, e.sibling) for e in ev1 if e.kind == "P2C"}
    r2 = "Both 'milk' and 'cream' are relevant."                                                    # co-mentioned but no marker
    ev2, _ = E2.extract_events(trace(["milk"], r2), tok, [dict(c) for c in CANDS], ["milk"])
    assert not [e for e in ev2 if e.kind == "P2C"]


def test_v2_list_copy_is_not_naming():
    copy = "\n".join(f"- {c['surface']}" for c in CANDS + CANDS[:2])                              # 8 bare candidate lines
    r = "The candidates are:\n" + copy + "\nNow decide."
    assert [f for (_, _, _, f) in E.namings(r, CANDS)].count("list") >= 6
    assert all(f != "list" for (_, _, _, f) in E2.namings(r, CANDS))
    r_short = "- milk is central\n- cream is not discussed"                                         # commentary lines still name
    assert sum(1 for (_, _, _, f) in E2.namings(r_short, CANDS) if f == "list") == 2


def test_wiki_v2_cued_comention():
    cands = [{"surface": "Garden"}, {"surface": "Gardening"}, {"surface": "Perennial plant"}]
    t = trace(["Garden"], "'Garden' or 'Gardening' could be relevant. Also 'Perennial plant' and 'Garden' are both fine.").replace("Final concepts:", "Final titles:")
    ev, s = W2.extract_events(t, tok, cands, ["Garden"])
    assert {e.sibling for e in ev if e.kind == "P2C"} == {"Gardening"} and s["adapter"] == "ls-v2"
    p, _ = W2.build_prompt({"candidates": [c["surface"] for c in cands], "document": "Title: Thyme"})
    assert "two to five" in p and W2.prompt_version_of(p) == "v2"


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1; print("PASS", name)
    print(f"LABELSET_TESTS_OK {n}")
