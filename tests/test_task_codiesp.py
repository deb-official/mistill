"""The CodiEsp-D adapter (DT-006 step 2, tasks/codiesp.py) on synthetic text with the toy Qwen-like tokenizer (CharTok: one
token per character, ' X' merged -- the clinical extractor's char mode): prompt / spans round trip and buckets, the parser
(uppercasing, the valid set, truncation, an unclosed block, the no-list fallback), the scorer and the aggregate, the clinical
events with the site tag (a reasoning that names two sibling codes -> a trace-site P2C; the final JSON list -> final-site
events), the uppercase inventory, relation / namings, degenerate, the donor rule and the registry entry.
Run: python tests/test_task_codiesp.py   (CPU)"""
import json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from _toktoys import CharTok                                             # noqa: E402
from mistill.events import Inventory, encode_with_offsets                # noqa: E402
from mistill.tasks import get_task                                       # noqa: E402
from mistill.tasks import codiesp as C                                   # noqa: E402

T = get_task("codiesp")
tok = CharTok()
INV = [["n18.9", "Enfermedad renal crónica, no especificada"], ["N18.1", "Enfermedad renal crónica, estadio 1"],
       ["n17.0", "Insuficiencia renal aguda con necrosis tubular"], ["i50.9", "Insuficiencia cardíaca, no especificada"],
       ["c54.1", "Neoplasia maligna de endometrio"], ["N18", "Enfermedad renal crónica"]]
CANDS = [[c.upper(), d] for c, d in INV[:5]]
DOC = "Paciente de 70 años con enfermedad renal crónica e insuficiencia cardíaca. " + "palabra " * 40


def trace(final, reasoning):
    return "<think>\n" + reasoning + "\n</think>\n\n" + json.dumps(final)


def inventory_dir():
    d = Path(tempfile.mkdtemp())
    (d / "inventory.json").write_text(json.dumps(INV, ensure_ascii=False))
    return d


def test_registry_and_spec():
    assert T is C.TASK and T.spec.name == "codiesp" and T.spec.event_kinds == ("P1", "P2", "P2C")
    assert T.spec.loss_phases == ("P2",)              # the loss uses P2 only: no locus head sets exist for this teacher (tasks/codiesp.py)
    assert T.spec.primary_metric_key == "micro_f1" and T.spec.gold_kind == "codes" and not T.spec.has_locus
    assert T.cfg.adapter == "codiesp-v1" and T.cfg.prompt_version == "v1" and T.cfg.doc_header == "DOCUMENT\n\n"


def test_prompt_roundtrip_and_buckets():
    p, sp = T.build_prompt({"candidates": CANDS, "document": DOC})
    assert p.startswith(T.cfg.cand_header + "N18.9 — Enfermedad renal crónica, no especificada\n")
    assert p.rstrip().endswith(T.instruction) and T.prompt_version_of(p) == "v1"
    assert T.spans_from_prompt(p) == sp
    for code, (s, e) in sp["code"].items():
        assert p[s:e] == code and p[sp["line"][code][0]:sp["line"][code][1]].startswith(code + C.SEP) and "\n" not in p[sp["line"][code][0]:sp["line"][code][1]]
        assert sp["cand"][code] == sp["line"][code] and p[sp["desc"][code][0]:sp["desc"][code][1]] == dict(CANDS)[code]      # cand = the whole line (the read-back's candidate tokens)
    assert p[sp["doc"][0]:sp["doc"][1]] == DOC and p[sp["instr"][0]:sp["instr"][1]] == T.instruction
    b = T.build_buckets(p, "<think>\nA. B.\n</think>")
    assert [x.code for x in b if x.kind == "line"] == [c for c, _ in CANDS] and sum(x.kind == "note" for x in b) >= 2
    assert any(x.kind == "instr" for x in b) and sum(x.kind == "trace" for x in b) >= 2
    p2, _ = T.build_prompt({"candidates": [{"surface": "n18.9", "desc": "x"}], "document": "d"})      # dict candidates, uppercased
    assert "N18.9 — x\n" in p2


def test_parser_uppercase_valid_truncation():
    valid = T.valid_set(inventory_dir())
    assert valid == {"N18.9", "N18.1", "N17.0", "I50.9", "C54.1", "N18"}
    t = trace(["n18.9", "I50.9", "n18.9", "Z99.9"], "x")
    pred, ok = T.parse_answer(t, valid)
    assert ok and pred == ["N18.9", "I50.9"]                                     # uppercased, de-duplicated, outside-inventory dropped
    assert T.parse_answer(t, valid, truncated=True) == ([], False)
    assert T.parse_answer("<think>\nunclosed [\"N18.9\"]", valid) == ([], False)
    assert T.parse_answer("<think>\nx\n</think>\nThe codes are n18.9 and c54.1.", valid) == (["N18.9", "C54.1"], True)   # no list: tail codes
    assert T.parse_answer("no reasoning block, codes N18.9 here", valid) == ([], False)                                 # never scraped
    assert T.parse_answer("direct answer [\"N18.9\"]", valid) == (["N18.9"], True)
    assert T.parse_answer("<think>\nx\n</think>\n[\"N18.9\", \"I50.9\"]", {"I50.9"}) == (["I50.9"], True)
    # valid=None (pack_screen.py): the shape filter, or $CODIESP_INVENTORY when set
    fresh = C.CodiespTask(T.cfg)
    assert fresh.parse_answer(trace(["n18.9", "zz"], "x")) == (["N18.9"], True)
    os.environ[C._ENV_INVENTORY] = str(inventory_dir() / "inventory.json")
    try:
        fresh = C.CodiespTask(T.cfg)
        assert fresh.parse_answer(trace(["n18.9", "Z99.9"], "x")) == (["N18.9"], True)
    finally:
        del os.environ[C._ENV_INVENTORY]


def test_scorer_aggregate_degenerate():
    s = T.score_example(["n18.9", "I50.9", "C54.1"], {"codes": ["N18.9", "N17.0"], "titles": ["N18.9", "N17.0"]})
    assert s["tp"] == 1 and s["n_pred"] == 3 and s["n_gold"] == 2 and abs(s["precision"] - 1 / 3) < 1e-9 and abs(s["recall"] - 0.5) < 1e-9
    assert abs(s["f1"] - 0.4) < 1e-9 and T.score_example([], ["N18.9"])["f1"] == 0.0
    agg = T.aggregate([{"pred": ["N18.9"], "gold": ["n18.9", "n17.0"], "answer_valid": True, "hit_cap": False, "n_gen_tokens": 10},
                       {"pred": ["N18.9"], "gold": ["N18.9"], "answer_valid": False, "hit_cap": True, "n_gen_tokens": 30}])
    assert agg["n"] == 2 and abs(agg["micro_recall"] - 1 / 3) < 1e-9 and agg["micro_precision"] == 1.0 and agg["answer_valid_rate"] == 0.5
    assert abs(agg["sample_f1"] - (2 / 3) / 2) < 1e-9 and agg["hit_cap_rate"] == 0.5 and agg["mean_gen_tokens"] == 20
    assert not T.degenerate(["N18.9"], 100, 16384) and T.degenerate(["N18.9"], 16384, 16384) and T.degenerate(["N18.9"] * 60, 10, 16384)


def test_inventory_uppercase_and_context():
    d = inventory_dir()
    store = T.load_inventory(d, tok)
    assert store.inventory.codes == sorted({"N18.9", "N18.1", "N17.0", "I50.9", "C54.1", "N18"})
    ctx = T.example_context(store, "ex0")
    assert isinstance(ctx, C.CodiespContext) and ctx.inventory is store.inventory and len(ctx) == 6 and ctx[0]["surface"].isupper()
    (d / "candidates.json").write_text(json.dumps({"version": "t", "examples": {"ex0": [{"surface": "n18.9", "desc": "x", "rank": 1, "score": 0.5, "completed": False}]}}))
    store = T.load_inventory(d, tok)
    ctx = T.example_context(store, "ex0")
    assert [c["surface"] for c in ctx] == ["N18.9"] and ctx.inventory.codes[0] == "C54.1"


def test_relation_and_namings():
    assert T.relation("N18.9", "N18.1") == "sibling" and T.relation({"surface": "n18.9"}, {"surface": "N18.1"}) == "sibling"
    assert T.relation("N18.9", "N18") == "broader" and T.relation("N18", "N18.9") == "narrower"
    assert T.relation("N18.9", "N17.0") is None and T.relation("N18.9", "N18.9") is None and T.relation("A00.1", "A00.12") == "narrower"
    cands = [{"surface": "N18.9"}, {"surface": "N18.1"}, {"surface": "I50.9"}]
    r = "Maybe N18.1, then N18.9 fits; n18.9 again lowercase; and Z99.9 is not a candidate."
    nm = T.namings(r, cands)
    assert [(r[s:e], ci, f) for s, e, ci, f in nm] == [("N18.1", 1, "code"), ("N18.9", 0, "code")]


def test_events_sibling_p2c_and_sites():
    inv = Inventory([c.upper() for c, _ in INV], tok)
    reasoning = "The case shows kidney disease. " + "word " * 12 + "First N18.1 is possible, but N18.9 fits better. " + "more " * 12 + "Also I50.9."
    t = trace(["N18.9", "I50.9"], reasoning)
    ctx = C.CodiespContext([{"surface": c, "desc": d} for c, d in CANDS], inv)
    ev, s = T.extract_events(t, tok, ctx, {"codes": ["n18.9", "i50.9"], "titles": ["n18.9", "i50.9"]}, seed=0)
    p2c = [e for e in ev if e.kind == "P2C"]
    assert p2c, s
    tr = [e for e in p2c if e.site == "trace"]
    assert any(e.code == "N18.9" and e.sibling == "N18.1" and e.is_gold for e in tr), [(e.code, e.sibling, e.site) for e in p2c]
    e = next(e for e in tr if e.code == "N18.9" and e.sibling == "N18.1")
    ids, offs = encode_with_offsets(tok, t)
    assert e.char_index == 4 and t[offs[e.q + 1][0]:offs[e.q + 1][1]] == "9" and e.target_id == ord("9") and e.competitor_ids == [ord("1")]
    assert offs[e.q + 1][0] < t.index("</think>")
    fin = [e for e in ev if e.site == "final" and e.kind != "NULL"]
    assert fin and all(offs[e.q + 1][0] > t.index("</think>") for e in fin) and any(e.kind == "P2C" and e.repeat for e in fin)
    assert all(e.site == "" for e in ev if e.kind == "NULL") and any(e.kind == "NULL" for e in ev)
    assert all(e.site in ("trace", "final") for e in ev if e.kind != "NULL")
    assert s["n_bad_tokenization"] == 0 and s["P2C_trace"] >= 1 and s["P2C_final"] >= 1 and s["final_found"] and s["n_items"] == 2
    assert s["n_matched"] == 2 and s["n_named"] == 3 and s["n_named_rejected"] == 1 and s["adapter"] == "codiesp-v1"
    pairs = {(p["code"], p["sibling"]): p for p in s["p2c_pairs"]}
    assert pairs[("N18.9", "N18.1")]["rel"] == "sibling" and pairs[("N18.9", "N18.1")]["code_gold"] and not pairs[("N18.9", "N18.1")]["sibling_gold"]
    assert s["n_lowercase_code_mentions"] == 0
    ev2, s2 = T.extract_events(t.replace("Also I50.9", "Also i50.9"), tok, inv, ["N18.9"], seed=0)     # an Inventory as ctx; lowercase = no event
    assert s2["n_lowercase_code_mentions"] == 1 and not any(e.code == "I50.9" and e.site == "trace" for e in ev2) and s2["n_candidates"] == 0
    assert not any(e.kind == "P2C" for _ in [0] for e in T.extract_events(trace(["N18.9"], "no codes named here at all"), tok, ctx, ["N18.9"])[0])


def test_teacher_events_and_donor_rule():
    inv = Inventory([c.upper() for c, _ in INV], tok)
    p, _ = T.build_prompt({"candidates": CANDS, "document": DOC})
    t = trace(["N18.9"], "First N18.1, but N18.9 is right.")
    ctx = C.CodiespContext([{"surface": c, "desc": d} for c, d in CANDS], inv)
    ev, _ = T.extract_events(t, tok, ctx, ["N18.9"])
    text = p + t
    _, offs = encode_with_offsets(tok, t)
    me = T.teacher_events(ev, offs, len(p), T.build_buckets(p, t), text)
    e = next(m for m in me if m.kind == "P2C")
    assert text[e.anchor] == "9" and e.spans["self_line"] and e.spans["sibling_lines"] and text[e.spans["self_line"][0][0]:].startswith("N18.9" + C.SEP)
    p2c = next(x for x in ev if x.kind == "P2C"); p2 = [x for x in ev if x.kind == "P2" and x.target_id != p2c.target_id]
    assert p2 and T.donor_compatible(p2c, p2[0]) and not T.donor_compatible(p2c, p2c)
    p1 = [x for x in ev if x.kind == "P1"]
    assert p1 and not T.donor_compatible(p2c, p1[0]) and T.classify_ab(["n18.9"], "N18.9", "N18.1") == "A_only"


def test_token_mode_store_and_events():
    """DT-006 §6c item 1 (the SmolLM3 clinical students on CodiEsp): load_inventory(mode="token") carries the mode into the events
    Inventory (the cross-tokenizer path of tasks/icd.py), so under a digit-merging tokenizer the adapter's extract_events yields
    chunk-level P2 decisions and the sibling P2C at the DIVERGING TOKEN, each still tagged with its site; the char path is unchanged."""
    from _toktoys import DigitTok
    tokS = DigitTok(); d = inventory_dir()
    store = T.load_inventory(d, tokS, mode="token")
    assert store.inventory.mode == "token" and ("N18.9", True) in store.inventory.code_ids and store.inventory.code_ids[("N18.9", True)] == [1000 + ord("N"), 5018, ord("."), 5009]
    assert T.load_inventory(d, tok).inventory.mode == "char" and not hasattr(T.load_inventory(d, tok).inventory, "code_ids")
    reasoning = "The case shows kidney disease. " + "word " * 12 + "First N18.1 is possible, but N18.9 fits better. " + "more " * 12 + "Also I50.9."
    t = trace(["N18.9", "I50.9"], reasoning)
    ctx = T.example_context(store, "ex-none")
    ev, s = T.extract_events(t, tokS, ctx, {"codes": ["n18.9", "i50.9"], "titles": ["n18.9", "i50.9"]}, seed=0)
    assert s["n_bad_tokenization"] == 0 and all(e.site in ("trace", "final") for e in ev if e.kind != "NULL")
    ids, offs = encode_with_offsets(tokS, t)
    p2 = sorted((x.char_index, x.prefix, x.competitor_ids) for x in ev if x.kind == "P2" and x.code == "N18.1")
    assert p2 == [(1, "N", [5017]), (4, "N18.", [5009])], p2                         # '18' vs '17' (one chunk decision), then '1' vs '9'
    p2c = [x for x in ev if x.kind == "P2C" and x.code == "N18.9" and x.sibling == "N18.1" and x.site == "trace"]
    assert p2c and p2c[0].target_id == 5009 and p2c[0].competitor_ids == [5001] and t[offs[p2c[0].q + 1][0]:offs[p2c[0].q + 1][1]] == "9"
    assert s["P2C_trace"] >= 1 and s["P2C_final"] >= 1 and any(e.kind == "P2C" and e.site == "final" and e.repeat for e in ev)
    assert {p["rel"] for p in s["p2c_pairs"] if p["code"] == "N18.9"} == {"sibling"}


def test_probe_stats():
    st = T.probe_stats("[\"n18.9\", \"N18\"]")
    assert st["n_codes"] == 2 and st["frac_bare_category"] == 0.5 and st["answer_list"]
    summ = T.probe_summary([dict(st, n_new=5), dict(st, n_new=7)])
    assert summ["probe_codes"] == 2.0 and summ["probe_new_tokens"] == 6.0


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1; print("PASS", name)
    print(f"CODIESP_TESTS_OK {n}")
