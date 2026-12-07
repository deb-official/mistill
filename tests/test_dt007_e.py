"""DT-007 Stage E, without a model or any MIMIC text: the PHI offset map, strip_dx's sameness to the training copies, the code
normalisation and Report choice, one synthetic chart through the build, the ICD prompt's regions, the site tag, the mapping check; and
the E reader against the two FROZEN readers on synthetic trees (every shared number equal), with its lock and mapping refusals."""
import ast, json, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts" / "dt007")); sys.path.insert(0, str(ROOT / "src"))
import test_dt007_b as TB                                                # noqa: E402  (the B fixtures: _rec, _tree)
import test_dt007_d1 as TD                                               # noqa: E402  (the D1 record fixture)
import lock as LK                                                        # noqa: E402
import mdace_build as MB                                                 # noqa: E402
import mdace_io as MI                                                    # noqa: E402
from mistill.prompts import INSTRUCTION, build_prompt                    # noqa: E402

PY = sys.executable
THR = {"meaningful": {"min_mean": 0.03, "every_seed_pair_median_positive": True}}


def _fn_src(path, name):
    tree = ast.parse(Path(path).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))]   # docstring
    fn.returns = None; [setattr(a, "annotation", None) for a in fn.args.args]
    return ast.dump(fn)


def test_strip_dx_is_the_training_one():
    mine = _fn_src(ROOT / "scripts/dt007/mdace_build.py", "strip_dx")
    for f in ("scripts/mimic_retriever.py", "scripts/build_mimic_trace_set_v2.py"):
        assert _fn_src(ROOT / f, "strip_dx") == mine, f
    src = (ROOT / "scripts/build_mimic_trace_set_v2.py").read_text()
    assert f'DX_MARKER = "{MB.DX_MARKER}"' in src and f'DX_MARKER = "{MB.DX_MARKER}"' in (ROOT / "scripts/mimic_retriever.py").read_text()
    assert MB.strip_dx("History: x.\nDischarge Diagnosis:\nA") == ("History: x.", True) and MB.strip_dx("no cut") == ("no cut", False)


def test_phi_map():
    t = "ab [**Name 1**] cd [**2101-1-1**]ef"
    pm = MB.PhiMap(t)
    assert pm.text == "ab ___ cd ___ef" and len(pm.reps) == 2
    b, e = t.index("cd"), t.index("cd") + 2                               # a span outside the placeholders keeps its characters
    assert pm.text[pm.begin(b):pm.end(e)] == "cd"
    b, e = t.index("ef"), len(t)
    assert pm.text[pm.begin(b):pm.end(e)] == "ef"
    s = t.index("[**Name"); assert pm.begin(s + 3) == 3 and pm.end(s + 3) == 6   # inside a placeholder -> its edges
    assert pm.text[pm.begin(0):pm.end(t.index("cd") + 2)] == "ab ___ cd"  # a span over a placeholder covers its ___
    assert MB.PhiMap("plain").text == "plain" and MB.PhiMap("plain").begin(3) == 3


def test_codes_and_report_choice():
    assert MB.norm_code("e119") == "E11.9" and MB.norm_code("I10") == "I10" and MB.norm_code(" N17.9 ") == "N17.9"
    ann = lambda k: [{"code_system": "ICD-10-CM", "code": "A00.0", "begin": 0, "end": 1}] * k
    notes = [{"note_id": 7, "category": "Discharge summary", "description": "Report", "annotations": ann(2)},
             {"note_id": 5, "category": "Discharge summary", "description": "Report", "annotations": ann(2)},
             {"note_id": 3, "category": "Discharge summary", "description": "Addendum", "annotations": ann(9)},
             {"note_id": 1, "category": "Physician", "description": "Report", "annotations": ann(9)}]
    assert MB.pick_report(notes)["note_id"] == 5                          # most CM spans among Reports, ties to the lower id
    notes[0]["annotations"] = ann(3); assert MB.pick_report(notes)["note_id"] == 7
    assert MB.pick_report(notes[2:3]) is None


def test_build_one_synthetic_chart():
    text = "HPI: fever [**Name**] and cough.\nCourse: pneumonia treated.\nDischarge Diagnosis:\npneumonia\n"
    a = lambda s, code, sysm="ICD-10-CM", occ=0: {"code_system": sysm, "code": code, "begin": [i for i in range(len(text)) if text.startswith(s, i)][occ],
                                                  "end": [i for i in range(len(text)) if text.startswith(s, i)][occ] + len(s)}
    adm = {"hadm_id": 11, "notes": [{"note_id": 1, "category": "Discharge summary", "description": "Report",
                                     "annotations": [a("fever", "R50.9"), a("cough", "R05"), a("pneumonia", "J18.9"), a("pneumonia", "J18.9", occ=1),
                                                     a("treated", "3E0", "ICD-10-PCS")]}]}
    rec, note, spans, cnt = MB.build_one(adm, {"TEXT": text, "SUBJECT_ID": "9"}, {"R50.9", "J18.9"})
    assert note == "HPI: fever ___ and cough.\nCourse: pneumonia treated." and rec["dx_section_removed"]
    assert spans == {"J18.9": [(note.index("pneumonia"), note.index("pneumonia") + 9)], "R50.9": [(5, 10)]}
    assert note[5:10] == "fever" and rec["gold"] == ["J18.9", "R50.9"] and rec["n_phi"] == 1
    assert cnt["spans_dropped_dx_cut"] == 1 and cnt["spans_out_of_inventory"] == 1 and cnt["spans_kept"] == 2 and cnt["spans_cm"] == 4


def test_regions_sites_mapping():
    note = "fever and cough\nmore"
    prompt, spans = build_prompt([("R50.9", "Fever, unspecified"), ("J18.9", "Pneumonia, unspecified organism")], note)
    reg = MI.regions(prompt)
    assert prompt[reg["doc"][0]:reg["doc"][1]] == note and prompt[reg["instr"][0]:reg["instr"][1]] == INSTRUCTION
    assert reg["line"] == spans["line"]
    m = MI.mapping(prompt, note, {"R50.9": [(0, 5)]}, reg); assert m == {"doc_equal": True, "n_spans": 1, "n_ok": 1}
    assert not MI.mapping(prompt, note + "x", {"R50.9": [(0, 5)]}, reg)["doc_equal"]

    class CharTok:                                                         # one token per character
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}
    trace = "<think>\nmaybe R50.9 here</think>\n[\"J18.9\"]"
    i_r, i_j = trace.index("R50.9"), trace.index("J18.9")
    evs = [NS(kind="P1", q=i_r - 1, site=""), NS(kind="P1", q=i_j - 1, site=""), NS(kind="NULL", q=2, site="")]
    MI.tag_sites(evs, trace, CharTok())
    assert [e.site for e in evs] == ["trace", "final", ""]
    evs = [NS(kind="P2", q=len("<think>\nno close R50") - 1, site="")]
    MI.tag_sites(evs, "<think>\nno close R50.9", CharTok()); assert evs[0].site == "trace"          # no </think>: all reasoning


def _run(cmd):
    return subprocess.run([PY] + [str(c) for c in cmd], capture_output=True, text=True)


def test_reader_equals_the_frozen_readers():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); repo = tmp / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n"); lk = tmp / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        thr = tmp / "THR.json"; thr.write_text(json.dumps(THR))
        inputs = [f"md_{100 + i}" for i in range(10)]
        pools = ("sup", "own", "random", "own_cx")
        b2 = {"teacher": [TB._rec(i, 0.8, pools=("teacher", "random")) for i in inputs]}
        d1 = {"teacher": [TD._rec(i, 3.0 - 0.02 * k) for k, i in enumerate(inputs)]}
        for s in range(3):
            b2[f"Qwen3-4B__mech__s{s}"] = [TB._rec(i, 0.9 + 0.01 * k + 0.003 * s, roles=("window", "P1"), pools=pools) for k, i in enumerate(inputs)]
            b2[f"Qwen3-4B__vanilla_bf16__s{s}"] = [TB._rec(i, 0.5 + 0.002 * k, roles=("window", "P1"), pools=pools) for k, i in enumerate(inputs)]
            b2[f"Qwen3-4B__mech_randheads_pool0_l0.3__s{s}"] = [TB._rec(i, 0.7, pools=pools) for i in inputs]
            d1[f"Qwen3-4B__mech__s{s}"] = [TD._rec(i, 3.0 - 0.01 * k - 0.001 * s) for k, i in enumerate(inputs)]
            d1[f"Qwen3-4B__vanilla_bf16__s{s}"] = [TD._rec(i, 3.6) for i in inputs]
        b2["Qwen3-4B__mech_nowindow_t1__s0"] = [TB._rec(i, 0.6, pools=pools) for i in inputs]
        d1["Qwen3-4B__mech_nowindow_t1__s0"] = [TD._rec(i, 3.5) for i in inputs]
        TB._tree(tmp / "B2", "mdace", b2); TB._tree(tmp / "D1", "mdace", d1)
        r = _run([ROOT / "scripts/dt007/evidence_heads_b2_read.py", "--root", tmp / "B2", "--batch", "mdace", "--lock", lk, "--repo", repo, "--out", tmp / "FB2"])
        assert r.returncode == 0, r.stdout + r.stderr
        r = _run([ROOT / "scripts/dt007/evidence_delete_read.py", "--root", tmp / "D1", "--batch", "mdace", "--lock", lk, "--thresholds", thr, "--repo", repo, "--out", tmp / "FD1"])
        assert r.returncode == 0, r.stdout + r.stderr
        r = _run([ROOT / "scripts/dt007/mdace_read.py", "--b2-root", tmp / "B2", "--d1-root", tmp / "D1", "--batch", "mdace", "--lock", lk, "--thresholds", thr,
                  "--repo", repo, "--out", tmp / "E"])
        assert r.returncode == 0, r.stdout + r.stderr
        fb2, fd1, e = (json.loads((tmp / f"{n}.json").read_text()) for n in ("FB2", "FD1", "E"))
        for frozen, mine in ((fb2, e["b2"]), (fd1, e["d1"])):
            for k in ("contrasts", "levels", "nowindow"):
                for key, v in frozen[k].items():
                    assert mine[k][key] == v, (k, key)
            assert mine["validity"] == frozen["validity"] and mine["decision"] == frozen["decision"]
        assert set(e["b2"]["contrasts"]) - set(fb2["contrasts"]) == {"own_cx|window|L_gwin", "own_cx|window|a_gwin"}   # the only additions
        assert e["decision"]["E-B2"]["positive"] and e["decision"]["E-D1"]["detected"]
        assert _run([ROOT / "scripts/dt007/mdace_read.py", "--b2-root", tmp / "B2", "--d1-root", tmp / "D1", "--lock", lk, "--thresholds", thr,
                     "--repo", repo, "--out", tmp / "E"]).stdout.startswith("exists, not overwritten")
        bad = dict(b2); bad["Qwen3-4B__mech__s0"] = b2["Qwen3-4B__mech__s0"][:-1] + [TB._rec(inputs[-1], 0, skipped=True)]
        TB._tree(tmp / "B2x", "mdace", bad)
        assert _run([ROOT / "scripts/dt007/mdace_read.py", "--b2-root", tmp / "B2x", "--d1-root", tmp / "D1", "--lock", lk, "--thresholds", thr,
                     "--repo", repo, "--out", tmp / "E2"]).returncode == 4
        (repo / "code.py").write_text("x = 2\n")
        assert _run([ROOT / "scripts/dt007/mdace_read.py", "--b2-root", tmp / "B2", "--d1-root", tmp / "D1", "--lock", lk, "--thresholds", thr,
                     "--repo", repo, "--out", tmp / "E3"]).returncode == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"ok {name}")
