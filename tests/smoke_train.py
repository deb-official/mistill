"""End-to-end plumbing smoke for precompute_targets.py + train_student.py with a tiny random
Qwen3 (teacher = student architecture, real Qwen3 tokenizer). CPU, ~1 min.
Usage: python tests/smoke_train.py <tokenizer-path> <workdir>"""
import json, subprocess, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.prompts import build_prompt

tok_path, work = sys.argv[1], Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(tok_path)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=4096, tie_word_embeddings=True)
for name in ("teacher", "student"):
    m = Qwen3ForCausalLM(cfg); m.save_pretrained(work / name); tok.save_pretrained(work / name)
inv = [("N18.9", "Chronic kidney disease, unspecified"), ("N18.1", "Chronic kidney disease, stage 1"), ("I50.9", "Heart failure, unspecified")]
data = work / "data"; traces = work / "traces" / "examples"
manifest = []
for i in range(3):
    note = " ".join(f"word{j}" for j in range(60)) + " chronic kidney disease and heart failure"
    prompt, spans = build_prompt(inv, note)
    ex = f"ex_{i:03d}"; (data / ex).mkdir(parents=True, exist_ok=True)
    (data / ex / "prompt.txt").write_text(prompt); (data / ex / "spans.json").write_text(json.dumps(spans))
    import hashlib
    manifest.append({"example_id": ex, "split": "train", "gold": ["N18.9", "I50.9"], "n_gold": 2,
                     "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]})
    (traces / ex).mkdir(parents=True, exist_ok=True)
    (traces / ex / "trace.txt").write_text("<think>\nThe kidney disease is chronic. So the code here is N18.9. Also I50.9 for heart failure.\n</think>\n[\"N18.9\", \"I50.9\"]")
    (traces / ex / "record.json").write_text(json.dumps({"answer_valid": True, "think_closed": True, "degenerate": False, "pred": ["N18.9", "I50.9"]}))
(data / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
(data / "inventory.json").write_text(json.dumps(inv))
here = Path(__file__).resolve().parents[1]
def run(*a):
    print("$", " ".join(a)); subprocess.run([sys.executable, *a], check=True)
run(str(here / "scripts/precompute_targets.py"), "--model", str(work / "teacher"), "--data", str(data), "--traces", str(work / "traces"), "--out", str(work / "targets"), "--topk", "8")
assert len(list((work / "targets").glob("*.pt"))) == 3
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"), "--targets", str(work / "targets"),
    "--arm", "vanilla", "--out", str(work / "run_vanilla"), "--epochs", "2", "--global-batch", "2", "--thinking", "--bf16-params", "--log-every", "1", "--ckpt-every", "1")
assert (work / "run_vanilla" / "done").exists() and (work / "run_vanilla" / "final" / "config.json").exists()
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--teacher", str(work / "teacher"), "--data", str(data), "--traces", str(work / "traces"), "--targets", str(work / "targets"),
    "--arm", "feature_kd", "--n-pairs", "2", "--n-attn", "8", "--out", str(work / "run_fkd"), "--epochs", "1", "--global-batch", "2", "--thinking", "--bf16-params", "--log-every", "1")
assert (work / "run_fkd" / "done").exists()
rows = [json.loads(l) for l in (work / "run_fkd" / "metrics.jsonl").read_text().splitlines()]
assert rows and rows[-1]["attn"] > 0 and rows[-1]["hid"] > 0, rows[-1]
# resume: stop after 0 s -> checkpoint; rerun completes
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"), "--targets", str(work / "targets"),
    "--arm", "vanilla", "--out", str(work / "run_resume"), "--epochs", "1", "--global-batch", "1", "--thinking", "--bf16-params", "--ckpt-every", "1", "--stop-after", "0.001")
assert (work / "run_resume" / "checkpoint.pt").exists() and not (work / "run_resume" / "done").exists()
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"), "--targets", str(work / "targets"),
    "--arm", "vanilla", "--out", str(work / "run_resume"), "--epochs", "1", "--global-batch", "1", "--thinking", "--bf16-params", "--ckpt-every", "1")
assert (work / "run_resume" / "done").exists()
print("SMOKE_TRAIN_OK")

# uld (cross-tokenizer L_CoT) plumbing with the same tokenizer: mapping is the identity
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"), "--targets", str(work / "targets"),
    "--arm", "vanilla", "--kl-mode", "uld", "--out", str(work / "run_uld"), "--epochs", "1", "--global-batch", "3", "--thinking", "--bf16-params", "--log-every", "1")
assert (work / "run_uld" / "done").exists()
# distillm2 arm: base-student "generations" = the teacher traces with a word changed
gen = work / "gen"; gen.mkdir(exist_ok=True)
for m in manifest:
    (gen / f"{m['example_id']}.txt").write_text("<think>\nMaybe kidney. So the code here is N18.1.\n</think>\n[\"N18.1\"]")
run(str(here / "scripts/train_student.py"), "--student", str(work / "student"), "--teacher", str(work / "teacher"), "--data", str(data), "--traces", str(work / "traces"),
    "--arm", "distillm2", "--student-traces", str(gen), "--kl-mode", "none", "--out", str(work / "run_d2"), "--epochs", "1", "--global-batch", "2", "--thinking", "--bf16-params", "--log-every", "1")
assert (work / "run_d2" / "done").exists()
rows = [json.loads(l) for l in (work / "run_d2" / "metrics.jsonl").read_text().splitlines()]
assert rows and rows[-1]["kl"] > 0 and rows[-1]["ce"] == 0, rows[-1]
print("SMOKE_D2_OK")

# LAS simulator: train on the tiny model, score the fake generations
run(str(here / "scripts/las_simulator.py"), "train", "--model", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"), "--out", str(work / "sim"), "--epochs", "1", "--global-batch", "2", "--bf16")
run(str(here / "scripts/las_simulator.py"), "score", "--sim", str(work / "sim" / "final"), "--data", str(data), "--traces", str(work / "traces"), "--generations", str(gen), "--split", "train", "--out", str(work / "las.json"))
las = json.loads((work / "las.json").read_text()); assert las["n"] == 3 and "LAS" in las
print("SMOKE_LAS_OK")

# ---- mech arm (DT-001): stored event-level targets, then a training step against them.
# Teacher and student are the same tiny architecture here, so one set of synthetic head sets
# serves both sides (w^T and w^S); what this exercises is the plumbing and the ablation flags.
import torch as _t
L_, H_ = cfg.num_hidden_layers, cfg.num_attention_heads
labels = [f"L{l}H{h}" for l in range(L_) for h in range(H_)]
hs = {}
for kind in ("P1", "P2", "P2C", "P1_locus"):
    I = _t.rand(L_ * H_)
    order = sorted(range(L_ * H_), key=lambda j: -I[j].item())
    hs[kind] = {"ranking_contrast": [labels[j] for j in order], "I_contrast": [float(x) for x in I]}
(work / "head_sets_contrast.json").write_text(json.dumps({k: hs[k] for k in ("P1", "P2", "P2C")}))
(work / "head_sets_locus.json").write_text(json.dumps({"P1_locus": hs["P1_locus"]}))
run(str(here / "scripts/precompute_targets.py"), "--mech", "--model", str(work / "teacher"),
    "--data", str(data), "--traces", str(work / "traces"), "--out", str(work / "mech"),
    "--head-sets", str(work / "head_sets_contrast.json"), "--locus-sets", str(work / "head_sets_locus.json"),
    "--k", "6", "--window", "3")
assert len(list((work / "mech").glob("*.mech.pt"))) == 3

mech_args = ["--student", str(work / "student"), "--data", str(data), "--traces", str(work / "traces"),
             "--targets", str(work / "targets"), "--arm", "mech", "--mech-targets", str(work / "mech"),
             "--student-head-sets", str(work / "head_sets_contrast.json"),
             "--student-locus-sets", str(work / "head_sets_locus.json"), "--k", "6",
             "--epochs", "1", "--global-batch", "2", "--thinking", "--bf16-params", "--log-every", "1"]
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech"))
assert (work / "run_mech" / "done").exists()
rows = [json.loads(l) for l in (work / "run_mech" / "metrics.jsonl").read_text().splitlines()]
assert rows and rows[-1]["rows"] > 0, rows[-1]                     # supervised rows actually aligned
assert rows[-1]["P1"] > 0 and rows[-1]["P2"] > 0, rows[-1]         # both phase terms are live
assert rows[-1]["ce"] > 0, rows[-1]                                # L_CoT still there
print("SMOKE_MECH_OK", {k: round(rows[-1][k], 4) for k in ("loss", "ce", "kl", "P1", "P2", "rows")})
# DT-014 run A: the near-miss key changes nothing on a note without a repeated key (this trace has no P2C group), and
# is recorded in the run's config
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech_nm"), "--target-key", "nearmiss")
rows_nm = [json.loads(l) for l in (work / "run_mech_nm" / "metrics.jsonl").read_text().splitlines()]
assert json.loads((work / "run_mech_nm" / "config.json").read_text())["target_key"] == "nearmiss"
assert json.loads((work / "run_mech" / "config.json").read_text())["target_key"] == "legacy"
assert len(rows) == len(rows_nm)
for a, b in zip(rows, rows_nm):
    assert a["rows"] == b["rows"] and abs(a["loss"] - b["loss"]) < 1e-6 and abs(a["P2"] - b["P2"]) < 1e-6, (a, b)
print("SMOKE_MECH_NEARMISS_OK")

# every ablation is a flag, and each one must change what it claims to and nothing else
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech_p1"),
    "--phases", "p1", "--terms", "attn", "--window", "0")
r1 = [json.loads(l) for l in (work / "run_mech_p1" / "metrics.jsonl").read_text().splitlines()][-1]
assert r1["P2"] == 0 and r1["P1"] > 0, r1                          # P2 switched off
assert r1["rows"] < rows[-1]["rows"], (r1["rows"], rows[-1]["rows"])   # window 0 drops the locus rows
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech_rand"),
    "--heads", "random", "--positions", "random")
r2 = [json.loads(l) for l in (work / "run_mech_rand" / "metrics.jsonl").read_text().splitlines()][-1]
assert r2["rows"] == rows[-1]["rows"] and r2["P1"] != rows[-1]["P1"], (r2, rows[-1])   # same signal, wrong place
cfg_mech = json.loads((work / "run_mech_rand" / "config.json").read_text())
assert cfg_mech["heads"] == "random" and cfg_mech["positions"] == "random" and cfg_mech["arm"] == "mech"
print("SMOKE_MECH_ABLATIONS_OK")

# DT-004 E16: the pools actually used are recorded in config.json, rebuildable from it without a model, and a
# --pool-file freezes the identities across training seeds (the file wins; the mismatch with a fresh draw is recorded)
sys.path.insert(0, str(here / "scripts"))
from train_student import student_pools, pools_equal
assert cfg_mech["pool_source"] == "drawn" and cfg_mech["pool_matches_draw"] is None and set(cfg_mech["pools"]) == {"P1", "P2", "P2C", "locus"}
rebuilt = student_pools(cfg_mech["student_head_sets"], cfg_mech["student_locus_sets"], cfg_mech["k"], cfg_mech["tau_scale"], cfg_mech["heads"],
                        cfg_mech["pool_seed_effective"], L_, H_, log=lambda m: None)
assert pools_equal(rebuilt, cfg_mech["pools"]), "config.json pools do not rebuild from the config"
pf = work / "pools" / "pool0.json"
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_pool_a"), "--heads", "random", "--pool-seed", "0", "--pool-file", str(pf))
pa = json.loads(pf.read_text()); cfg_a = json.loads((work / "run_pool_a" / "config.json").read_text())
assert pa["meta"]["pool_seed"] == 0 and pools_equal(pa["pools"], cfg_a["pools"]) and cfg_a["pool_source"] == "drawn"
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_pool_b"), "--heads", "random", "--seed", "1", "--pool-file", str(pf))
cfg_b = json.loads((work / "run_pool_b" / "config.json").read_text())
assert pools_equal(cfg_b["pools"], pa["pools"]) and cfg_b["pool_source"].startswith("file:") and cfg_b["pool_matches_draw"] is False, (cfg_b["pool_source"], cfg_b["pool_matches_draw"])
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_pool_c"), "--heads", "random", "--seed", "1")
cfg_c = json.loads((work / "run_pool_c" / "config.json").read_text())
assert not pools_equal(cfg_c["pools"], pa["pools"]) and cfg_c["pool_seed_effective"] == 1
hd_cfg = json.loads((work / "run_mech" / "config.json").read_text())
assert hd_cfg["pool_source"] == "hd" and pools_equal(hd_cfg["pools"], student_pools(hd_cfg["student_head_sets"], hd_cfg["student_locus_sets"], hd_cfg["k"], hd_cfg["tau_scale"], "hd", 0, L_, H_, log=lambda m: None))
print("SMOKE_POOL_FILE_OK")

# ---- DT-004: one complete QA path on a synthetic public fixture through the task registry (PLAN §5.1, review S3):
# render -> P1-free targets (P2 / P2C pools only, no locus file) -> a P1-free mech training -> evaluation -> M1 -> selection
sys.path.insert(0, str(here / "scripts"))
from mistill.tasks import musique as mq
QA = [{"id": f"2hop__{i}_{i + 100}", "question": q, "answer": a, "answer_aliases": al, "origin_split": "train", "order": i, "group_id": f"t{i}", "n_hops": 2,
       "composing_ids": [i, i + 100], "support_idx": [0, 2],
       "paragraphs": [{"idx": 0, "title": t0, "paragraph_text": p0, "is_supporting": True}, {"idx": 1, "title": "Rice University", "paragraph_text": "Rice University is a private research university in Houston. It was chartered in 1891.", "is_supporting": False},
                      {"idx": 2, "title": t2, "paragraph_text": p2, "is_supporting": True}]}
      for i, (q, a, al, t0, p0, t2, p2) in enumerate([
          ("When was the institute that owned The Collegian founded?", "1960", [], "The Collegian (Houston Baptist University)", "The Collegian is the student newspaper of Houston Baptist University.", "Houston Baptist University", "Houston Baptist University was founded in 1960 by the Union Baptist Association."),
          ("In which city is the university that publishes The Daily Texan?", "Austin", ["Austin, Texas"], "The Daily Texan", "The Daily Texan is the student newspaper of the University of Texas at Austin.", "University of Texas at Austin", "The University of Texas at Austin is a public university in Austin, Texas, founded in 1883."),
          ("Who founded the company that makes the Model T?", "Henry Ford", [], "Ford Model T", "The Ford Model T is an automobile produced by Ford Motor Company from 1908 to 1927.", "Ford Motor Company", "Ford Motor Company was founded by Henry Ford in 1903 in Detroit.")])]
QT = ["<think>\nThe Collegian is owned by Houston Baptist University. The founder could be Rice University but no. Houston Baptist University was founded in 1960, so the answer is 1960.\n</think>\nAnswer: 1960",
      "<think>\nThe Daily Texan belongs to the University of Texas at Austin. The answer might be Houston, but the passage says Austin, Texas. So the answer is Austin.\n</think>\nAnswer: Austin",   # an ANCHORED alternative (v1.2+: generic hedges make no candidate)
      "<think>\nThe Model T is made by Ford Motor Company. Ford Motor Company was founded by Henry Ford; the answer might be Henry Ford.\n</think>\nAnswer: Henry Ford"]
qd, qt = work / "qa_data", work / "qa_traces" / "examples"
qd.mkdir(exist_ok=True); man, cands = [], {}
for ex, tr in zip(QA, QT):
    prompt, spans, cs = mq.render_example(ex)
    (qd / ex["id"]).mkdir(exist_ok=True); (qd / ex["id"] / "prompt.txt").write_text(prompt); (qd / ex["id"] / "spans.json").write_text(json.dumps(spans))
    cands[ex["id"]] = cs
    man.append({"example_id": ex["id"], "split": "train", "gold": {"answer": ex["answer"], "aliases": ex["answer_aliases"]}, "group_id": ex["group_id"], "n_hops": 2,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]})
    (qt / ex["id"]).mkdir(parents=True, exist_ok=True); (qt / ex["id"] / "trace.txt").write_text(tr)
    (qt / ex["id"] / "record.json").write_text(json.dumps({"answer_valid": True, "think_closed": True, "degenerate": False, "pred": ex["answer"]}))
(qd / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
(qd / "candidates.json").write_text(json.dumps({"version": mq.CAND_VERSION, "examples": cands}))
qa_sets = {k: hs[k] for k in ("P2", "P2C")}                         # a QA head-set file carries no P1 and no locus
(work / "qa_head_sets.json").write_text(json.dumps(qa_sets))
run(str(here / "scripts/precompute_targets.py"), "--task", "musique", "--model", str(work / "teacher"), "--data", str(qd), "--traces", str(work / "qa_traces"),
    "--out", str(work / "qa_targets_logit"), "--topk", "8")
run(str(here / "scripts/precompute_targets.py"), "--task", "musique", "--mech", "--model", str(work / "teacher"), "--data", str(qd), "--traces", str(work / "qa_traces"),
    "--out", str(work / "qa_mech"), "--head-sets", str(work / "qa_head_sets.json"), "--k", "6")
assert len(list((work / "qa_mech").glob("*.mech.pt"))) == 3
mc = json.loads((work / "qa_mech" / "mech_config.json").read_text())
assert mc["task"] == "musique" and set(mc["pools"]) == {"P2", "P2C"}, mc["pools"].keys()
import torch as _t2
rec = _t2.load(next((work / "qa_mech").glob("*.mech.pt")), weights_only=False)
assert set(rec["phases"]) == {"P2"} and all(e["kind"] in ("P2", "P2C") for e in rec["events"]) and rec["phases"]["P2"]["p"].shape[0] > 0
qa_args = ["--task", "musique", "--student", str(work / "student"), "--data", str(qd), "--traces", str(work / "qa_traces"), "--targets", str(work / "qa_targets_logit"),
           "--arm", "mech", "--mech-targets", str(work / "qa_mech"), "--student-head-sets", str(work / "qa_head_sets.json"), "--k", "6",
           "--epochs", "1", "--global-batch", "3", "--thinking", "--bf16-params", "--log-every", "1", "--probe-every", "1", "--probe-notes", "1", "--probe-tokens", "8"]
run(str(here / "scripts/train_student.py"), *qa_args, "--out", str(work / "run_qa_mech"))
rows = [json.loads(l) for l in (work / "run_qa_mech" / "metrics.jsonl").read_text().splitlines()]
last = [r for r in rows if r.get("kind") != "probe"][-1]
assert last["rows"] > 0 and last["P2"] > 0 and last["P1"] == 0 and last["ce"] > 0, last          # P1-free: the P2 term is live, no P1 term, no dummy data
probes = [r for r in rows if r.get("kind") == "probe"]; assert probes and "probe_has_answer" in probes[0], probes[:1]
cfg_qa = json.loads((work / "run_qa_mech" / "config.json").read_text())
assert cfg_qa["task"] == "musique" and set(cfg_qa["pools"]) == {"P2", "P2C"}
run(str(here / "scripts/train_student.py"), *qa_args, "--out", str(work / "run_qa_rand"), "--heads", "random", "--pool-seed", "0", "--pool-file", str(work / "pools" / "qa_pool0.json"))
assert set(json.loads((work / "pools" / "qa_pool0.json").read_text())["pools"]) == {"P2", "P2C"}
run(str(here / "scripts/eval_student.py"), "--task", "musique", "--model", str(work / "run_qa_mech" / "final"), "--data", str(qd), "--traces", str(work / "qa_traces"),
    "--split", "train", "--out", str(work / "eval_qa"), "--thinking", "--max-new-tokens", "12", "--batch", "3")
mj = json.loads((work / "eval_qa" / "metrics.json").read_text())
assert mj["task"] == "musique" and mj["n"] == 3 and {"answer_f1", "answer_em", "answer_valid_rate", "hit_cap_rate"} <= set(mj) and len(mj["per_instance"]["answer_f1"]) == 3
run(str(here / "scripts/eval_mechanism.py"), "--task", "musique", "--model", str(work / "run_qa_mech" / "final"), "--data", str(qd), "--traces", str(work / "qa_traces"),
    "--split", "train", "--out", str(work / "eval_qa"))
mech_j = json.loads((work / "eval_qa" / "mechanism.json").read_text())
assert mech_j["task"] == "musique" and set(mech_j) >= {"P2", "P2C", "NULL"} and "P1" not in mech_j and mech_j["P2C"]["n_events"] > 0
# selection through the task: two fake validation cells (answer_f1 within the band -> the M1 P2C tie-break decides; the floor excludes a third)
sel = work / "sel"; sel.mkdir(exist_ok=True)
for lam, f1, valid, p2c in (("0.03", 0.50, 0.95, 0.60), ("0.1", 0.505, 0.96, 0.70), ("0.3", 0.60, 0.40, 0.90)):
    d = sel / f"Qwen3-4B__mech_mq_l{lam}__s0"; d.mkdir(exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"n": 10, "split": "val", "answer_f1": f1, "answer_valid_rate": valid}))
    (d / "mechanism.json").write_text(json.dumps({"P2C": {"frac_positive": p2c}}))
out = subprocess.run([sys.executable, str(here / "scripts/select_lambda.py"), "--eval-dir", str(sel), "--task", "musique", "--family", "mech_mq", "--tie", "0.01",
                      "--valid-floor", "0.5", "--json", str(sel / "pick.json")], capture_output=True, text=True, check=True).stdout
pick = json.loads((sel / "pick.json").read_text())
assert pick["pick"] == 0.1 and pick["below_floor"] == ["0.3"] and pick["metric"] == "answer_f1", (pick, out)
print("SMOKE_QA_PATH_OK", {k: round(last[k], 4) for k in ("loss", "ce", "P2", "rows")}, {k: mj[k] for k in ("answer_f1", "answer_valid_rate")})

# the generation probe: statistics only, no note text, and it must actually fire
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech_probe"),
    "--probe-every", "1", "--probe-notes", "1", "--probe-tokens", "16")
rows = [json.loads(l) for l in (work / "run_mech_probe" / "metrics.jsonl").read_text().splitlines()]
probes = [r for r in rows if r.get("kind") == "probe"]
assert probes, rows[-1]
p0 = probes[0]
assert set(p0) >= {"probe_n_notes", "probe_codes", "probe_bare_category", "probe_think_closed", "probe_answer_list", "probe_new_tokens"}
# the standardised write term trains and logs its parts
run(str(here / "scripts/train_student.py"), *mech_args, "--out", str(work / "run_mech_znote"), "--write-norm", "znote")
rz = [json.loads(l) for l in (work / "run_mech_znote" / "metrics.jsonl").read_text().splitlines()][-1]
assert rz["P1_write"] > 0 and rz["P1_attn"] > 0 and abs(rz["P1"] - (rz["P1_attn"] + rz["P1_write"] + rz["P1_inter"])) < 1e-3, rz
assert json.loads((work / "run_mech_znote" / "config.json").read_text())["write_norm"] == "znote"
print("SMOKE_ZNOTE_OK", {k: round(rz[k], 4) for k in ("P1_attn", "P1_write", "P1_inter", "P2_write")})
assert p0["probe_n_notes"] == 1 and p0["probe_new_tokens"] > 0, p0
assert (work / "run_mech_probe" / "done").exists()
print("SMOKE_PROBE_OK", {k: v for k, v in p0.items() if k.startswith("probe_")})
