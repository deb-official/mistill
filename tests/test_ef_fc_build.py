"""Synthetic checks of scripts/rebuttal/ef_fc_build.py (DT-006 step 3, A1-FC; design memo A1-FC §1 item 2): a tiny source
set (2 cases x 4 conditions) built with the REAL mistill.prompts.build_prompt from 5 fake candidates and a fake note,
then the forced-choice derivation. No MIMIC data, no model, no generation."""
import hashlib, importlib, importlib.util, json, subprocess, sys, types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "scripts" / "rebuttal" / "ef_fc_build.py"
sys.path.insert(0, str(HERE.parent / "src"))
from mistill.prompts import HEADER, INSTRUCTION, NOTE_MARK, SEP, build_prompt, spans_from_prompt   # noqa: E402

# ef_fc_build imports ef_common, whose import chain (pilot_teacher_mimic, attn_capture) names torch / transformers at
# module level but never calls them here; on a laptop venv without them, stand in with empty modules (the cluster has both).
STUBS = {"torch": (), "transformers": ("AutoConfig", "AutoModelForCausalLM", "AutoTokenizer")}
STUB_PRELUDE = ("import importlib, sys, types\n"
                f"for name, attrs in {STUBS!r}.items():\n"
                "    try:\n        importlib.import_module(name)\n"
                "    except ImportError:\n"
                "        m = types.ModuleType(name); [setattr(m, a, object) for a in attrs]; sys.modules[name] = m\n")
exec(STUB_PRELUDE)

spec = importlib.util.spec_from_file_location("ef_fc_build", SCRIPT)
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
CONDS = ("original", "flipped", "irrelevant", "order")
EXPECTED = {"original": "A", "flipped": "B", "irrelevant": "A", "order": "A"}

INV = [("I50.9", "Heart failure, unspecified"), ("I50.1", "Left ventricular failure, unspecified"),
       ("J18.9", "Pneumonia, unspecified organism"), ("E11.9", "Type 2 diabetes mellitus without complications"),
       ("N17.9", "Acute kidney failure, unspecified")]
DESC = dict(INV)
NOTE = ("Patient admitted with dyspnea and bilateral edema.\n\nEcho shows reduced ejection fraction; "
        "heart failure exacerbation treated with diuresis.\n\nDischarged home.")


def sha16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def spans_of(note, word, m0):
    """Prompt-coordinate spans of every occurrence of `word` in the note."""
    out, i = [], note.find(word)
    while i >= 0:
        out.append([i + m0, i + m0 + len(word)]); i = note.find(word, i + 1)
    return out


def make_source(root, prefix="ef_conf"):
    """2 cases (A, B) = (I50.9, I50.1) and (J18.9, N17.9) with ef_build_cases' layout: one frozen list per case, the
    order control swaps A and B, the flipped / irrelevant notes change one word each."""
    cases = [("efc_t001", "I50.9", "I50.1"), ("efc_t002", "J18.9", "N17.9")]
    rows = {c: [] for c in CONDS}
    for ex, A, B in cases:
        cid = f"{ex}__{A}__{B}"
        cands = list(INV)                                            # A and B already displayed; B may sit before A
        pos = {c: j for j, (c, _) in enumerate(cands)}
        swapped = list(cands); swapped[pos[A]], swapped[pos[B]] = cands[pos[B]], cands[pos[A]]
        notes = {"original": NOTE, "flipped": NOTE.replace("heart failure", "ventricular failure"),
                 "irrelevant": NOTE.replace("diuresis", "antibiotics"), "order": NOTE}
        for cond in CONDS:
            lst = swapped if cond == "order" else cands
            p, sp = build_prompt(lst, notes[cond])
            m0 = p.index(NOTE_MARK) + len(NOTE_MARK)
            ev_a = spans_of(notes[cond], "heart", m0) if cond != "flipped" else []
            ev_b = spans_of(notes[cond], "ventricular", m0)
            ev = sorted(ev_a + ev_b)
            sham = spans_of(notes[cond], "Discharged", m0)
            sp = dict(sp); sp.update({"evidence_a": ev_a, "evidence_b": ev_b, "evidence": ev, "sham": sham, "note_offset": m0})
            d = root / f"{prefix}_{cond}" / cid; d.mkdir(parents=True)
            (d / "prompt.txt").write_text(p); (d / "note.txt").write_text(notes[cond]); (d / "spans.json").write_text(json.dumps(sp))
            rows[cond].append({"example_id": cid, "note_example_id": ex, "note_id": f"n{ex[-1]}", "patient": ex, "split": "dev",
                               "cond": cond, "expected": EXPECTED[cond], "A": A, "B": B, "gold": [A], "n_gold": 1,
                               "n_candidates": len(cands), "prompt_sha256": sha16(p), "prompt_chars": len(p), "note_chars": len(notes[cond]),
                               "pos_A": pos[A] if cond != "order" else pos[B], "pos_B": pos[B] if cond != "order" else pos[A],
                               "n_evidence_spans": len(ev), "n_sham_spans": len(sham), "evidence_tokens": 3 * len(ev), "sham_tokens": 3,
                               "sham_deficit": 0, "n_prompt_tokens": 999})
    for cond in CONDS:
        (root / f"{prefix}_{cond}" / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[cond]))
        (root / f"{prefix}_{cond}" / "inventory.json").write_text(json.dumps(INV))
    return [f"{ex}__{A}__{B}" for ex, A, B in cases], rows


def load(root, prefix, cond):
    d = root / f"{prefix}_{cond}"
    return [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()], d


def test_self_check_reproduces_build_prompt():
    pair = [("I50.9", DESC["I50.9"]), ("I50.1", DESC["I50.1"])]
    p0, s0 = build_prompt(pair, NOTE)
    p1, s1 = M.build_prompt_with_instruction(pair, NOTE, INSTRUCTION)
    assert p0 == p1 and s0 == s1
    M.self_check(pair, NOTE)
    assert M.build_prompt_with_instruction(pair, NOTE, M.FC_INSTRUCTION)[0] != p0


def test_build(tmp_path):
    ids, src_rows = make_source(tmp_path)
    rec = M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC")
    assert rec["n_cases"] == 2 and rec["counts"] == {c: 2 for c in CONDS}
    assert rec["fc_instruction_sha256"] == hashlib.sha256(M.FC_INSTRUCTION.encode()).hexdigest()
    build = json.loads((tmp_path / "ef_confFC_BUILD.json").read_text())
    assert build["source_prefix"] == "ef_conf" and build["counts"] == rec["counts"] and "timestamp" in build and "git_commit" in build
    for cond in CONDS:
        rows, d = load(tmp_path, "ef_confFC", cond)
        srows, sd = load(tmp_path, "ef_conf", cond)
        assert [r["example_id"] for r in rows] == ids
        assert (d / "inventory.json").read_text() == (sd / "inventory.json").read_text()
        for r, s in zip(rows, srows):
            cid, A, B = r["example_id"], r["A"], r["B"]
            p, sp = (d / cid / "prompt.txt").read_text(), json.loads((d / cid / "spans.json").read_text())
            sp_src, p_src = json.loads((sd / cid / "spans.json").read_text()), (sd / cid / "prompt.txt").read_text()
            # note byte-identical
            assert (d / cid / "note.txt").read_bytes() == (sd / cid / "note.txt").read_bytes()
            note = (d / cid / "note.txt").read_text()
            # candidate block = exactly the pair, in the condition's order, with the displayed descriptions
            block = p[len(HEADER):p.index(NOTE_MARK)]
            want = [f"{B}{SEP}{DESC[B]}", f"{A}{SEP}{DESC[A]}"] if cond == "order" else [f"{A}{SEP}{DESC[A]}", f"{B}{SEP}{DESC[B]}"]
            assert block.splitlines() == want
            # the instruction is FC_INSTRUCTION, the layout build_prompt's
            m0 = p.index(NOTE_MARK) + len(NOTE_MARK)
            assert p[m0:] == f"{note}\n\n{M.FC_INSTRUCTION}\n"
            assert INSTRUCTION not in p
            # recovered candidate channels match the recorded ones
            rec_sp = spans_from_prompt(p)
            assert {k: sp[k] for k in ("code", "desc", "line")} == rec_sp
            assert set(rec_sp["code"]) == {A, B}
            assert p[sp["desc"][A][0]:sp["desc"][A][1]] == DESC[A] and p[sp["code"][B][0]:sp["code"][B][1]] == B
            # shifted evidence / sham spans point at the same text; counts preserved; note_offset recomputed
            assert sp["note_offset"] == m0 and sp["note_offset"] != sp_src["note_offset"]
            delta = m0 - sp_src["note_offset"]
            for ch in ("evidence_a", "evidence_b", "evidence", "sham"):
                assert len(sp[ch]) == len(sp_src[ch])
                for (a, b), (a0, b0) in zip(sp[ch], sp_src[ch]):
                    assert (a, b) == (a0 + delta, b0 + delta) and p[a:b] == p_src[a0:b0]
            assert len(sp["evidence"]) == 1 and len(sp["sham"]) == 1
            if cond == "flipped":
                assert sp["evidence_a"] == [] and [p[a:b] for a, b in sp["evidence_b"]] == ["ventricular"]
            else:
                assert [p[a:b] for a, b in sp["evidence_a"]] == ["heart"] and sp["evidence_b"] == []
            assert [p[a:b] for a, b in sp["sham"]] == ["Discharged"]
            # manifest fields
            assert r["cond"] == cond and r["expected"] == EXPECTED[cond] == s["expected"]
            assert r["n_candidates"] == 2 and (r["pos_A"], r["pos_B"]) == ((1, 0) if cond == "order" else (0, 1))
            assert (r["source_pos_A"], r["source_pos_B"]) == (s["pos_A"], s["pos_B"])
            assert r["prompt_sha256"] == sha16(p) and r["prompt_chars"] == len(p) and r["note_chars"] == len(note)
            assert r["source_prompt_sha256"] == s["prompt_sha256"] == sha16(p_src)
            assert r["fc_instruction_sha256"] == rec["fc_instruction_sha256"]
            assert r["n_evidence_spans"] == s["n_evidence_spans"] and r["n_sham_spans"] == s["n_sham_spans"]
            assert "n_prompt_tokens" not in r and r["source_n_prompt_tokens"] == 999
            for k in ("gold", "patient", "note_id", "evidence_tokens", "split"):
                assert r[k] == s[k]
    # the four FC manifests share one case order, as ef_generate asserts
    orders = [[r["example_id"] for r in load(tmp_path, "ef_confFC", c)[0]] for c in CONDS]
    assert all(o == orders[0] for o in orders)


def test_refuse_overwrite_and_force(tmp_path):
    make_source(tmp_path)
    M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC")
    first = {c: (tmp_path / f"ef_confFC_{c}" / "manifest.jsonl").read_text() for c in CONDS}
    with pytest.raises(SystemExit) as e:
        M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC")
    assert "REFUSED" in str(e.value)
    rec = M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC", force=True)
    assert {c: (tmp_path / f"ef_confFC_{c}" / "manifest.jsonl").read_text() for c in CONDS} == first      # deterministic
    assert rec["counts"] == {c: 2 for c in CONDS}


def test_case_filter_and_missing_case(tmp_path):
    ids, _ = make_source(tmp_path)
    rec = M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC", case_ids=[ids[1]])
    assert rec["n_cases"] == 1 and rec["cases_filtered"]
    assert [r["example_id"] for r in load(tmp_path, "ef_confFC", "order")[0]] == [ids[1]]
    with pytest.raises(AssertionError):
        M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC2", case_ids=["nope__X__Y"])
    assert not (tmp_path / "ef_confFC2_original").exists()


def test_description_fallback_and_failure(tmp_path):
    """A pair code missing from the displayed block (ef_build_cases never writes one, but the rule is: prompt, then
    inventory.json, else fatal)."""
    ids, _ = make_source(tmp_path)
    assert M.pair_descriptions({"original": [("I50.9", "x")]}, "I50.9", "I50.1", {"I50.1": "inv"}, "c") == ("x", "inv")
    with pytest.raises(SystemExit):
        M.pair_descriptions({"original": [("I50.9", "x")]}, "I50.9", "I50.1", {}, "c")
    with pytest.raises(AssertionError):                                   # two different displayed descriptions
        M.pair_descriptions({"original": [("I50.9", "x")], "order": [("I50.9", "y")]}, "I50.9", "I50.1", {"I50.1": "inv"}, "c")


def test_tampered_source_refused(tmp_path):
    ids, _ = make_source(tmp_path)
    f = tmp_path / "ef_conf_flipped" / ids[0] / "prompt.txt"
    f.write_text(f.read_text().replace("Discharged", "Released"))        # prompt no longer matches its manifest hash
    with pytest.raises(AssertionError):
        M.build_fc_sets(tmp_path, "ef_conf", "ef_confFC")
    assert not (tmp_path / "ef_confFC_original").exists()                 # nothing written on failure


def test_cli_ledger_filter_and_stdout(tmp_path):
    ids, _ = make_source(tmp_path)
    cases = tmp_path / "cases.jsonl"; ledger = tmp_path / "approval_ledger.csv"
    cases.write_text("".join(json.dumps({"case_id": i, "A": i.split("__")[1], "B": i.split("__")[2]}) + "\n" for i in ids))
    ledger.write_text("case_id,A,B,decision,reason_code,date\n" + f"{ids[0]},I50.9,I50.1,accept,,2026-10-29\n" + f"{ids[1]},J18.9,N17.9,exclude,rule2,2026-10-29\n")
    launcher = STUB_PRELUDE + f"import runpy; sys.argv[0] = {str(SCRIPT)!r}; runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
    cmd = [sys.executable, "-c", launcher, "--data-root", str(tmp_path), "--source-prefix", "ef_conf", "--out-prefix", "ef_confFC",
           "--cases", str(cases), "--ledger", str(ledger), "--accepted-only"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "1 cases (source 2, filtered)" in r.stdout and "fc_instruction sha256" in r.stdout
    assert NOTE[:20] not in r.stdout and "DISCHARGE SUMMARY" not in r.stdout and "expert clinical coder" not in r.stdout
    assert [x["example_id"] for x in load(tmp_path, "ef_confFC", "original")[0]] == [ids[0]]
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode != 0 and "REFUSED" in (r2.stdout + r2.stderr)
    r3 = subprocess.run(cmd + ["--force"], capture_output=True, text=True)
    assert r3.returncode == 0, r3.stderr
