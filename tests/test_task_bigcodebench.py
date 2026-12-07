"""The BigCodeBench adapter (DT-005 programming screen) on fabricated traces with the REAL Qwen3 tokenizer (the dot-attachment
of the pre-tokenizer is the point): prompt / spans round trip, buckets, the parser, import resolution (aliases, `import os.path`,
module from-imports, from-imported names), the call census (method calls / class-qualified / from-import calls skipped,
repeats), P2 under the dot-prefixed trie, a re.search-style P2C named in the reasoning, a shared-prefix P2C at k >= 1, NULL
events, the teacher spans, the scorer hooks, the A / B classifier.
Run: BCB_TOK=<dir with a Qwen3 tokenizer> python tests/test_task_bigcodebench.py   (CPU)"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoTokenizer                                   # noqa: E402
from mistill.events import encode_with_offsets                           # noqa: E402
from mistill.tasks import bigcodebench as bcb                            # noqa: E402

tok = AutoTokenizer.from_pretrained(os.environ.get("BCB_TOK", "Qwen/Qwen3-14B"))
INV = bcb.ApiInventory({
    "re": ["compile", "findall", "finditer", "fullmatch", "match", "search", "split", "sub"],
    "numpy": ["arange", "argmax", "argmin", "argsort", "array", "mean", "random", "sum"],
    "numpy.random": ["choice", "rand", "randint", "seed"],
    "os": ["listdir", "makedirs", "path", "remove"],
    "os.path": ["basename", "exists", "isfile", "join"],
    "matplotlib": ["pyplot"],
    "matplotlib.pyplot": ["figure", "subplots", "title"],
    "pandas": ["DataFrame", "concat", "merge", "read_csv"],
    "datetime": ["date", "datetime", "timedelta"],
    "mylib": ["fullmatch", "fullstop", "other"],
}, tok)
EX = {"task_id": "BigCodeBench/9999", "complete_prompt": 'import re\nimport numpy as np\n\ndef task_func(s, a):\n    """\n    Check s against a pattern.\n\n    Requirements:\n    - re\n    - numpy\n    """\n'}
CODE = ("import re\nimport os.path\nimport numpy as np\nimport pandas as pd\nimport mylib\nfrom matplotlib import pyplot as plt\n"
        "from datetime import datetime\nfrom re import search as srch\n\n"
        "def task_func(s, a, df):\n    m = re.fullmatch(r'\\d+', s)\n    i = np.argmax(a)\n    j = np.argmax(a)\n    np.random.seed(0)\n"
        "    p = os.path.join('x', 'y')\n    g = df.groupby('k')\n    d = datetime.strptime(s, '%Y')\n    t = datetime.now()\n"
        "    fig, ax = plt.subplots()\n    q = srch('a', s)\n    z = mylib.fullstop(s)\n    return m, i, p, g, d, t, z\n")
TRACE = ("<think>\nThe requirement says the whole string must match. Should I use re.match or re.fullmatch? re.match only anchors at the "
         "start, so `fullmatch` is right; re.search would find a match anywhere. For the index np.argsort is not needed, np.argmax gives it. "
         "Maybe mylib.fullmatch here, but no: the stop variant.\n</think>\nHere is the code.\n```python\n" + CODE + "```\n")


def test_prompt_buckets_parser():
    prompt, spans = bcb.build_prompt(EX)
    assert prompt.endswith(bcb.INSTRUCTION + "\n") and bcb.spans_from_prompt(prompt) == spans, (bcb.spans_from_prompt(prompt), spans)
    assert prompt[spans["instr"][0]:spans["instr"][1]] == bcb.INSTRUCTION and bcb.prompt_version_of(prompt) == "v1"
    b = bcb.build_buckets(prompt, TRACE)
    kinds = [x.kind for x in b]
    assert kinds[0] == "other" and "instr" in kinds and kinds.count("code") >= 2 and kinds.count("trace") >= 3
    code, ok = bcb.parse_answer(TRACE)
    assert ok and code == CODE.rstrip("\n"), repr(code[-40:])
    assert bcb.parse_answer("<think>\nunclosed ```python\nx=1\n```") == ("", False)
    assert bcb.parse_answer(TRACE, truncated=True) == ("", False)
    two = TRACE + "\nAnd a variant:\n```python\nimport re\nx = re.search('a', 'b')\n```\n"
    assert bcb.parse_answer(two)[0].endswith("x = re.search('a', 'b')")      # the LAST block
    assert bcb.parse_answer("no think, just\n```python\nx = 1\n```")[0] == "x = 1"


def test_imports_and_census():
    mods, names = bcb.import_maps(CODE, INV)
    assert mods["re"] == "re" and mods["np"] == "numpy" and mods["pd"] == "pandas" and mods["os"] == "os" and mods["plt"] == "matplotlib.pyplot"
    assert names["datetime"] == "datetime.datetime" and names["srch"] == "re.search"
    calls, census = bcb.code_calls(CODE, mods, names, INV)
    got = [(m, a) for _, _, m, a in calls]
    assert got == [("re", "fullmatch"), ("numpy", "argmax"), ("numpy", "argmax"), ("numpy.random", "seed"), ("os.path", "join"),
                   ("matplotlib.pyplot", "subplots"), ("mylib", "fullstop")], got
    assert census["method_calls"] == 1 and census["from_import_attr_calls"] == 2 and census["from_import_name_calls"] == 1, census
    for dot, end, m, a in calls:
        assert CODE[dot] == "." and CODE[dot + 1:end] == a
    bad = "import re\nx = re.fullmatch(\nimport numpy as np"       # does not parse: the line regex still resolves the imports
    assert bcb.import_maps(bad, INV)[0] == {"re": "re", "np": "numpy"}
    doc = ('import numpy as np\ndef f(a):\n    """\n    >>> np.random.seed(0)\n    >>> np.argsort(a)\n    """\n'
           '    # np.argmin(a) would be wrong\n    s = "np.mean(a)"\n    return np.argmax(a)\n')
    calls, census = bcb.code_calls(doc, *bcb.import_maps(doc, INV), INV)
    assert [(m, a) for _, _, m, a in calls] == [("numpy", "argmax")] and census["in_literal_calls"] == 4, census


def test_events():
    ev, s = bcb.extract_events(TRACE, tok, INV, {"task_id": EX["task_id"]}, seed=0)
    assert s["final_code_found"] and s["answer_valid"] and s["bad_tokenization"] == 0, s
    assert s["module_qualified_calls"] == 7 and s["repeat_calls"] == 1 and s["distinct_calls"] == 6 and s["method_calls"] == 1, s
    ids, offs = encode_with_offsets(tok, TRACE)
    code0 = TRACE.rindex("```python\n") + len("```python\n")
    p2 = [e for e in ev if e.kind == "P2"]; p2c = [e for e in ev if e.kind == "P2C"]
    assert all(e.site == "final" and offs[e.q + 1][0] >= code0 for e in p2 + p2c)
    # every event's target is the token the trace actually emitted at q + 1, never among its competitors
    assert all(ids[e.q + 1] == e.target_id and e.target_id not in e.competitor_ids for e in p2 + p2c)
    fm = [e for e in p2 if e.code == "re.fullmatch"]
    assert fm and fm[0].char_index == 0 and TRACE[offs[fm[0].q + 1][0]] == "."            # the decision token carries the dot
    first = {encode_with_offsets(tok, "." + a)[0][0] for a in INV.modules["re"] if a != "fullmatch"}
    assert set(fm[0].competitor_ids) == first - {fm[0].target_id}, (fm[0].competitor_ids, first)
    by = {(e.code, e.sibling): e for e in p2c}
    assert ("re.fullmatch", "re.match") in by and ("re.fullmatch", "re.search") in by, sorted(by)
    e = by[("re.fullmatch", "re.match")]
    m_ids = encode_with_offsets(tok, ".match")[0]
    assert e.competitor_ids == [m_ids[0]] and e.char_index == 0 and e.N_positions, e
    assert ("numpy.argmax", "numpy.argsort") in by and not any(k[1] == "numpy.random" for k in by)   # a submodule is not an alternative
    # the shared-prefix pair: fullstop vs fullmatch of mylib share '.full' -> P2 and P2C at k >= 1
    fs = by.get(("mylib.fullstop", "mylib.fullmatch"))
    a_ids = encode_with_offsets(tok, ".fullstop")[0]; b_ids = encode_with_offsets(tok, ".fullmatch")[0]
    if a_ids[0] == b_ids[0]:
        assert fs is not None and fs.char_index > 0 and fs.prefix.startswith("full"), fs
        assert any(e.code == "mylib.fullstop" and e.char_index > 0 for e in p2)
    assert s["P2C_forms"].get("qualified", 0) >= 3, s["P2C_forms"]
    nulls = [e for e in ev if e.kind == "NULL"]
    assert nulls and all(e.target_id not in e.competitor_ids for e in nulls)
    call_tok = {e.q + 1 for e in p2}
    assert all(min(abs(n.q - c) for c in call_tok) > 0 for n in nulls)
    # teacher spans: prefix from the dot to the decision at k >= 1, empty at k = 0
    text = "PROMPT import re\n" + TRACE
    me = bcb.teacher_events([x for x in ev if x.kind in ("P2", "P2C")], offs, len("PROMPT import re\n"), [], text)
    for m, x in zip(me, [x for x in ev if x.kind in ("P2", "P2C")]):
        if x.char_index == 0:
            assert m.spans["prefix"] == []
        else:
            (a, b), = m.spans["prefix"]
            assert text[a] == "." and text[a + 1:b] == x.prefix, (text[a:b], x.prefix)


def test_no_code_and_hooks():
    ev, s = bcb.extract_events("<think>\nhmm re.match\n</think>\nNo code here.", tok, INV, None)
    assert not s["final_code_found"] and not [e for e in ev if e.kind != "NULL"]
    assert bcb.score_example("x = 1", {"task_id": "t", "passed": True, "status": "pass"}) == {"passed": True, "status": "pass"}
    assert bcb.score_example("", {"task_id": "t", "passed": True})["passed"] is False
    agg = bcb.aggregate([{"passed": True, "answer_valid": True}, {"passed": False, "answer_valid": True}, {"answer_valid": False}])
    assert abs(agg["pass_at_1"] - 1 / 3) < 1e-9 and agg["n_scored"] == 2 and abs(agg["answer_valid_rate"] - 2 / 3) < 1e-9
    assert bcb.classify_ab("m = re.fullmatch(p, s)", "re.search", "re.fullmatch") == "B_only"
    assert bcb.classify_ab("m = re.search(p, s)", ["re.search"], ["re.fullmatch"]) == "A_only"
    assert bcb.classify_ab("x = 1", "re.search", "re.fullmatch") == "neither"
    ps = bcb.probe_stats("```python\nx = 1\n```")
    assert ps["has_code"] and ps["code_lines"] == 1


def test_alternative_used_in_final_code_is_not_rejected():
    # the reasoning weighs re.match against re.fullmatch; when the final code calls re.match too, match is not a rejected alternative
    code2 = CODE.replace("    i = np.argmax(a)\n", "    i = np.argmax(a)\n    k = re.match(r'a', s)\n")
    trace2 = TRACE.replace(CODE, code2)
    ev, summ = bcb.extract_events(trace2, tok, INV, {"task_id": "x"})
    sib = {(e.code, e.sibling) for e in ev if e.kind == "P2C"}
    assert ("re.fullmatch", "re.match") not in sib and summ["p2c_alt_used_in_final"] >= 1, (sib, summ)
    ev1, summ1 = bcb.extract_events(TRACE, tok, INV, {"task_id": "x"})
    assert ("re.fullmatch", "re.match") in {(e.code, e.sibling) for e in ev1 if e.kind == "P2C"}
    assert any(p["code"] == "re.fullmatch" and p["sibling"] == "re.match" for p in summ1["p2c_pairs"])
    assert "n_bad_tokenization" in summ1 and "n_P2C_with_S" in summ1          # the keys the pinned attribute_heads.py indexes


def test_v2_weighed_callable_alternatives_only():
    from mistill.tasks import get_task
    T2 = get_task("bigcodebench_v2")
    ev, summ = T2.extract_events(TRACE, tok, INV, {"task_id": "x"})
    sib = {(e.code, e.sibling) for e in ev if e.kind == "P2C"}
    assert ("re.fullmatch", "re.match") in sib and ("numpy.argmax", "numpy.argsort") in sib, sib
    assert summ["adapter"] == "v2"
    inv2 = bcb.ApiInventory({"json": ["JSONDecodeError", "dumps", "load", "loads"]}, tok)
    code = "import json\n\ndef task_func(s):\n    return json.loads(s)\n"
    tr = ("<think>\nUse json.loads, but catch json.JSONDecodeError; not json.load, which needs a file.\n</think>\n```python\n" + code + "```\n")
    ev2, s2 = T2.extract_events(tr, tok, inv2, {"task_id": "y"})
    sib2 = {(e.code, e.sibling) for e in ev2 if e.kind == "P2C"}
    assert ("json.loads", "json.load") in sib2 and not any(x[1].endswith("JSONDecodeError") for x in sib2) and s2["p2c_v2_noncallable"] >= 1, (sib2, s2)


def test_trace_site_events_first_mentions():
    from mistill.tasks import get_task
    T = get_task("bigcodebench_t")
    ev, summ = T.extract_events(TRACE, tok, INV, {"task_id": "x"})
    tr = [e for e in ev if e.site == "trace"]
    assert summ["P2C_trace"] >= 1 and any(e.kind == "P2C" and e.code == "re.fullmatch" and e.sibling == "re.match" for e in tr), summ
    assert {e.site for e in ev} == {"final", "trace", ""} or {e.site for e in ev} >= {"final", "trace"}


def test_trace_site_clinical_donors():
    from mistill.tasks import get_task
    T, Tt = get_task("bigcodebench_tci"), get_task("bigcodebench_t")
    ev, _ = T.extract_events(TRACE, tok, INV, {"task_id": "x"})
    evt, _ = Tt.extract_events(TRACE, tok, INV, {"task_id": "x"})
    assert [(e.kind, e.q, e.site) for e in ev] == [(e.kind, e.q, e.site) for e in evt]       # the same events as bigcodebench_t
    p2 = next(e for e in ev if e.kind == "P2" and e.site == "trace"); p2c = next(e for e in ev if e.kind == "P2C" and e.site == "trace")
    other = next(e for e in ev if e.kind == "P2" and e.site == "trace" and e.target_id != p2c.target_id)
    assert T.donor_compatible(p2c, other) and not Tt.donor_compatible(p2c, other)               # P2 <-> P2C donors, as clinically
    assert not T.donor_compatible(p2c, p2c) and T.spec.name == "bigcodebench_tci"


R1_PROMPT = ('import numpy as np\nimport matplotlib.pyplot as plt\n\ndef task_func(n):\n    """\n    Plot a sine wave.\n\n    Returns:\n'
             '    plt.Axes: the axes.\n\n    Example:\n    >>> ax = task_func(3)\n    >>> plt.close()\n    """\n')
R1_CODE = ("import numpy as np\nimport matplotlib.pyplot as plt\n\ndef task_func(n):\n    x = np.linspace(0, 1, n)\n    fig, ax = plt.subplots()\n"
           "    ax.plot(x, np.sin(2 * np.pi * x))\n    return ax\n")
R1_TRACE = ("<think>\nDraft:\n\ndef task_func(n):\n    \"\"\"\n    Returns:\n    plt.Axes: the axes.\n    >>> plt.close()\n    \"\"\"\n"
            "Use np.linspace for x and np.sin(2 * np.pi * x) for y; then plt.subplots for the axes, not plt.figure.\n</think>\n"
            "```python\n" + R1_CODE + "```\n")
R1_MODS = {"numpy": ["linspace", "pi", "sin"], "matplotlib": ["pyplot"], "matplotlib.pyplot": ["Axes", "close", "figure", "subplots"]}
R1_KINDS = {"numpy": {"linspace": "function", "pi": "noncallable", "sin": "function"},
            "matplotlib.pyplot": {"Axes": "class", "close": "function", "figure": "function", "subplots": "function"}}


def test_r1_prompt_copies_and_nonapi_attributes():
    # bigcodebench_tci_r1 (record §4.9 (g), §6.5): reasoning lines that copy prompt lines (the docstring's type line, a doctest line)
    # mention nothing, and a non-callable attribute (np.pi) carries no trace-site event; bigcodebench_tci keeps both
    from mistill.tasks import get_task
    T, T1 = get_task("bigcodebench_tci"), get_task("bigcodebench_tci_r1")
    inv = bcb.ApiInventory(R1_MODS, tok)
    ctx = copy.copy(inv); ctx.prompt_lines = bcb.prompt_lines(R1_PROMPT + "\n" + bcb.INSTRUCTION + "\n"); ctx.kinds = R1_KINDS
    ev0, _ = T.extract_events(R1_TRACE, tok, inv, {"task_id": "x"})
    ev1, s1 = T1.extract_events(R1_TRACE, tok, ctx, {"task_id": "x"})
    p0 = {(e.code, e.sibling) for e in ev0 if e.kind == "P2C" and e.site == "trace"}
    p1 = {(e.code, e.sibling) for e in ev1 if e.kind == "P2C" and e.site == "trace"}
    assert ("matplotlib.pyplot.subplots", "matplotlib.pyplot.Axes") in p0 and ("numpy.sin", "numpy.linspace") in p0, p0
    assert any("numpy.pi" in a + b for a, b in p0), p0
    assert p1 == {("matplotlib.pyplot.figure", "matplotlib.pyplot.subplots"), ("numpy.sin", "numpy.linspace")}, p1
    assert s1["r1_prompt_copy_mentions"] == 2 and s1["r1_nonapi_mentions"] == 1 and s1["adapter"] == "v1.1+trace+r1", s1
    assert not any(e.code == "numpy.pi" for e in ev1 if e.site == "trace")                     # no P2 at a constant either
    assert [(e.kind, e.q) for e in ev0 if e.site != "trace"] == [(e.kind, e.q) for e in ev1 if e.site != "trace"]   # final site + NULL unchanged
    try:
        T1.extract_events(R1_TRACE, tok, inv, {"task_id": "x"})
        raise AssertionError("r1 without the prompt lines and kinds must fail")
    except ValueError:
        pass


def test_r1_inventory_and_example_context():
    from mistill.tasks import get_task
    T1 = get_task("bigcodebench_tci_r1")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); (d / "bcb9999").mkdir()
        (d / "api_inventory.json").write_text(json.dumps({"modules": R1_MODS}))
        (d / "api_kinds.json").write_text(json.dumps({"kinds": R1_KINDS}))
        (d / "bcb9999" / "prompt.txt").write_text(R1_PROMPT + "\n" + bcb.INSTRUCTION + "\n")
        inv = T1.load_inventory(d, tok)
        ctx = T1.example_context(inv, "bcb9999")
        assert ctx.kinds["numpy"]["pi"] == "noncallable" and "plt.Axes: the axes." in ctx.prompt_lines and ">>> plt.close()" in ctx.prompt_lines
        assert bcb.INSTRUCTION not in ctx.prompt_lines and not hasattr(inv, "prompt_lines") and ctx.modules is inv.modules
        _, s = T1.extract_events(R1_TRACE, tok, ctx, {"task_id": "x"})
        assert s["r1_prompt_copy_mentions"] == 2 and s["r1_nonapi_mentions"] == 1, s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL PASS")
