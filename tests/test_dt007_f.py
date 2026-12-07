"""DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b), without a model or any MIMIC text: the Stage F pass is Stage E's `run` with exactly the
stated substitutions; the prompt locator; the arm registry; the Stage F reader against the FROZEN Stage E reader on a synthetic tree both
can read (the primary equal to the last digit), its secondaries, and its lock / completeness / mapping refusals; the regression comparator."""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts" / "dt007")); sys.path.insert(0, str(ROOT / "src"))
import test_dt007_b as TB                                                # noqa: E402  (the B fixtures: _rec, _tree)
import lock as LK                                                        # noqa: E402
import f_regress as FR                                                   # noqa: E402

E_SRC = ROOT / "scripts/dt007/mdace_evidence_heads.py"; F_SRC = ROOT / "scripts/dt007/mdace_evidence_heads_x.py"
SUBS = [
    ('    log(f"E-B2 evidence heads: {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")',
     '    log(f"F-B2 evidence heads ({args.event_mode} events): {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")'),
    ('"own_sets": args.own_sets, "own_sets_cx": args.own_sets_cx,',
     '"own_sets": args.own_sets, "own_sets_cx": args.own_sets_cx, "event_mode": args.event_mode,'),
    ('    inv = task.load_inventory(data, tok)\n',
     '    inv = task.load_inventory(data, tok, mode=args.event_mode)                                      # F: the student\'s event mode\n'),
    ('        p0 = text.index(prompt)\n',
     '        p0 = locate_prompt(text, prompt)                                                            # F: a template may trim the prompt\n'),
]


def _run_src(path):
    s = Path(path).read_text(); return s[s.index("def run(args):"):s.index("def main():")]


def test_pass_is_stage_e_run_with_the_stated_substitutions_only():
    e = _run_src(E_SRC)
    for a, b in SUBS:
        assert e.count(a) == 1, a
        e = e.replace(a, b)
    assert e == _run_src(F_SRC)
    f = F_SRC.read_text()
    assert "from mdace_evidence_heads import build_pools" in f and "import evidence_heads as EH" in f and "import mdace_io as MI" in f


def _locate():
    src = F_SRC.read_text(); i = src.index("def locate_prompt("); j = src.index("def run(args):")
    ns = {}; exec(src[i:j], ns); return ns["locate_prompt"]


def test_locate_prompt():
    lp = _locate(); prompt = "HEAD\nline\nNOTE body.\n\nInstruction.\n"
    assert lp("<u>" + prompt + "</u>", prompt) == 3                                   # the template keeps the prompt: Stage E's text.index
    assert lp("<u>" + prompt.rstrip() + "</u><a>", prompt) == 3                       # a trimming template (Llama-3.1)
    with pytest.raises(ValueError):
        lp("<u>something else</u>", prompt)
    with pytest.raises(ValueError):
        lp("<u>" + prompt.rstrip() + "</u>" + prompt.rstrip(), prompt)                # not unique
    with pytest.raises(ValueError):
        lp("<u></u>", " \n")


def test_arm_registry():
    q = "source scripts/dt007/stage_f_arms.sh; s=keep; for st in Qwen3-8B Llama-3.1-8B-Instruct DeepSeek-R1-Distill-Llama-8B; do f_arms $st; f_flags $st; echo \"$st|$F_YF|$F_EM|$F_BASE|$F_MISTILL|$F_RAND|$F_ARMS\"; done; echo $s; f_arms Falcon3-7B-Instruct 2>/dev/null || echo refused"
    out = subprocess.run(["bash", "-c", q], capture_output=True, text=True, cwd=ROOT).stdout.strip().splitlines()
    rows = {l.split("|")[0]: l.split("|") for l in out[:3]}
    assert rows["Qwen3-8B"][1:3] == ["2.0", "char"] and rows["Llama-3.1-8B-Instruct"][1:3] == ["1.0", "token"] and rows["DeepSeek-R1-Distill-Llama-8B"][1:3] == ["1.0", "token"]
    assert rows["Qwen3-8B"][4] == "Qwen3-8B__mech_l0.1__s{}" and rows["Llama-3.1-8B-Instruct"][4] == "Llama-3.1-8B-Instruct__mech_l0.03__s{}"
    assert rows["DeepSeek-R1-Distill-Llama-8B"][4] == "DeepSeek-R1-Distill-Llama-8B__mech_l0.01__s{}"
    assert len(rows["Qwen3-8B"][6].split()) == 7 and len(rows["Llama-3.1-8B-Instruct"][6].split()) == 5 and rows["Llama-3.1-8B-Instruct"][5] == ""
    assert rows["Llama-3.1-8B-Instruct"][6].split()[0] == "base-Llama-3.1-8B-Instruct"
    assert out[3] == "keep" and out[4] == "refused"                                   # the caller's variables survive; an unlisted student is refused


def _arms(n=14, seeds=(0, 1, 2), st="Qwen3-4B", lam=""):
    inputs = [f"md_{i}" for i in range(n)]; rng = np.random.default_rng(3)
    arms = {}
    for s in seeds:
        arms[f"{st}__mech{lam}__s{s}"] = [TB._rec(i, 0.9 + 0.05 * rng.random(), roles=("window", "P1", "P2C")) for i in inputs]
        arms[f"{st}__vanilla_bf16__s{s}"] = [TB._rec(i, 0.5 + 0.05 * rng.random(), roles=("window", "P1", "P2C")) for i in inputs]
    arms[f"base-{st}"] = [TB._rec(i, 0.4 + 0.05 * rng.random(), roles=("window", "P1", "P2C")) for i in inputs]
    teacher = [TB._rec(i, 0.8, pools=("teacher", "random")) for i in inputs]
    return inputs, arms, teacher


def test_reader_primary_equals_the_frozen_stage_e_reader():
    import mdace_read as ER
    import mdace_read_f as FRD
    inputs, arms, teacher = _arms()
    e = ER.b2_result({**arms, "teacher": teacher}, "mdace")
    f = FRD.f_result(arms, teacher, "Qwen3-4B", "Qwen3-4B__mech__s{}", "Qwen3-4B__vanilla_bf16__s{}", "base-Qwen3-4B", (0, 1, 2))
    pe = e["contrasts"]["own|window|L_gwin"]["bf16_mistill_minus_cotkd"]; pf = f["contrasts"]["own|window|L_gwin"]["mistill_minus_cotkd"]
    for k in ("n_inputs", "mean", "ci95", "median", "per_seed_pair_median", "sign", "detected"):
        assert pe[k] == pf[k], k
    for cell in ("own|window|a_gwin", "own|P1|L_gwin", "own|P2C|L_gwin", "sup|window|L_gwin", "random|window|L_gwin"):
        assert e["contrasts"][cell]["bf16_mistill_minus_cotkd"]["mean"] == f["contrasts"][cell]["mistill_minus_cotkd"]["mean"], cell
    assert e["validity"] == f["validity"] and e["decision"]["positive"] == f["decision"]["positive"] is True
    assert e["levels"]["own|window|L_gwin"]["Qwen3-4B__mech__s0"] == f["levels"]["own|window|L_gwin"]["Qwen3-4B__mech__s0"]
    c = f["contrasts"]["own|window|L_gwin"]
    assert c["mistill_minus_untrained"]["mean"] > c["cotkd_minus_untrained"]["mean"] > 0 and c["mistill_minus_cotkd_s1"]["seeds"] == [1]
    d = [np.mean([FRD.B2R.per_input_any(arms[f"Qwen3-4B__mech__s{s}"], "own", "window", "L_gwin")[i] - FRD.B2R.per_input_any(arms["base-Qwen3-4B"], "own", "window", "L_gwin")[i] for s in (0, 1, 2)]) for i in inputs]
    assert abs(c["mistill_minus_untrained"]["mean"] - float(np.mean(d))) < 1e-12


def test_reader_cli_and_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); repo = tmp / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n")
        lk = tmp / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        st = "Llama-3.1-8B-Instruct"; inputs, arms, teacher = _arms(seeds=(0, 1), st=st, lam="_l0.03")
        TB._tree(tmp / "F", "mdace", arms); TB._tree(tmp / "E", "mdace", {"teacher": teacher})
        cmd = lambda out, root="F", seeds=("0", "1"): [sys.executable, str(ROOT / "scripts/dt007/mdace_read_f.py"), "--root", str(tmp / root), "--teacher-root", str(tmp / "E"),
                                                       "--student", st, "--mistill", st + "__mech_l0.03__s{}", "--cotkd", st + "__vanilla_bf16__s{}", "--base", "base-" + st,
                                                       "--seeds", *seeds, "--lock", str(lk), "--repo", str(repo), "--out", str(tmp / out)]
        r = subprocess.run(cmd("R"), capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads((tmp / "R.json").read_text()); md = (tmp / "R.md").read_text()
        assert res["decision"]["positive"] and res["decision"]["n_inputs"] == len(inputs) and res["seeds"] == [0, 1] and "POSITIVE" in md and "untrained" in md
        before = (tmp / "R.json").read_text(); r = subprocess.run(cmd("R"), capture_output=True, text=True)
        assert "not overwritten" in r.stdout and (tmp / "R.json").read_text() == before
        assert subprocess.run(cmd("R2", seeds=("0", "1", "2")), capture_output=True, text=True).returncode == 2            # a missing arm
        bad = dict(arms); bad[st + "__mech_l0.03__s0"] = [TB._rec(inputs[0], 0.9, skipped=True)] + arms[st + "__mech_l0.03__s0"][1:]
        TB._tree(tmp / "Fx", "mdace", bad)
        assert subprocess.run(cmd("R3", root="Fx"), capture_output=True, text=True).returncode == 4                          # a mapping mismatch
        (repo / "code.py").write_text("x = 2\n")
        assert subprocess.run(cmd("R4"), capture_output=True, text=True).returncode == 3                                     # the lock


def test_regression_comparator():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); recs = [dict(TB._rec(f"md_{i}", 0.7 + 0.01 * i, pools=("sup", "own", "random")), n_prompt=10, T=20) for i in range(4)]
        ref = [dict(r, events=[dict(e, mass=dict(e["mass"], own_cx=e["mass"]["own"])) for e in r["events"]]) for r in recs]   # Stage E has one more pool
        TB._tree(tmp / "new", "mdace", {"a": recs}); TB._tree(tmp / "ref", "mdace", {"a": ref})
        r = FR.compare(tmp / "new/a/mdace", tmp / "ref/a/mdace")
        assert r["inputs"] == 4 and r["structure_equal"] == 4 and r["max_abs_diff"] == 0.0 and r["pools"] == ["own", "random", "sup"] and r["mass_exact"] == r["mass_values"]
        ref[0]["events"][0]["q"] = 11; ref[1]["events"][0]["mass"]["sup"]["gwin"] += 0.5
        TB._tree(tmp / "ref2", "mdace", {"a": ref})
        r = FR.compare(tmp / "new/a/mdace", tmp / "ref2/a/mdace")
        assert r["structure_equal"] == 3 and r["bad"] == ["md_0.json"] and abs(r["max_abs_diff"] - 0.5) < 1e-9
