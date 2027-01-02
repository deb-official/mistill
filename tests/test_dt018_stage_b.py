import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "scripts", ROOT / "scripts/dt016", ROOT / "scripts/dt018"):
    sys.path.insert(0, str(path))

import build_stage_b_cohort as C
import read_stage_b as RB
import stage_b as B
import stage_b_cell as CELL
import stage_b_submit as SUBMIT


def config(arm):
    result = {"n_examples": 493, "epochs": 2, "global_batch": 8, "kl_mode": "uld", "bf16_params": False}
    if arm == "cot":
        return result
    result.update({"target_key": "nearmiss", "lambda_p1": 0.01, "lambda_p2": 0.01,
                   "terms": {"full": "attn,inter", "aattn": "attn", "attn_only": "attn",
                             "event_weight": "attn,write,inter"}[arm]})
    if arm == "event_weight":
        result.update({"lambda_p1": 1.0, "lambda_p2": 1.0})
    if arm == "aattn":
        result["heads"] = "attn_mass"
    if arm == "event_weight":
        result.update({"event_weight": B.EVENT_MULTIPLIER, "event_mode": "token"})
    return result


def ranking():
    return {kind: {"ranking_contrast": [f"L{i}H0" for i in range(40)]} for kind in ("P1", "P2", "P2C")}


def make_frozen_tree(tmp_path):
    tree = tmp_path / "tree"
    artifacts = tree / "artifacts"
    for arm in B.ARMS:
        for seed in B.SEEDS:
            name = B.run_name(arm, seed)
            final = artifacts / "DT-001/runs" / name / "final"
            final.mkdir(parents=True)
            (final / "config.json").write_text(json.dumps({"model": "synthetic"}))
            (final.parent / "config.json").write_text(json.dumps(config(arm)))
            (final / "weights.safetensors").write_bytes(f"{name} weights".encode())
            ranking_dir = artifacts / f"HD-S-{name}"
            ranking_dir.mkdir()
            (ranking_dir / "head_sets_contrast.json").write_text(json.dumps(ranking()))
    (tree / "envs").mkdir(parents=True, exist_ok=True)
    (tree / "envs" / B.SIMPLE_ICD_WHEEL).write_bytes(b"synthetic wheel")
    for side in ("student", "teacher"):
        path = artifacts / "DT-018" / f"pools_{side}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"side": side}))
    return tree


def make_repo(tmp_path, tree, selected=0.01):
    repo = tmp_path / "repo"
    results = repo / "results"
    results.mkdir(parents=True)
    (results / "DT-018_STAGE_A.json").write_text(json.dumps({"stage_b": {"selected_dose": selected}}))
    preparation = {"PASS": True, "pool_sha256": {}}
    for side in ("student", "teacher"):
        preparation["pool_sha256"][side] = B.sha256(tree / f"artifacts/DT-018/pools_{side}.json")
    (results / "DT-018_PREPARE_FULL.json").write_text(json.dumps(preparation))
    (results / "DT-018_EVENT_CALIBRATION_A5_VERIFIED.json").write_text(
        json.dumps({"PASS": True, "doses": {"0.01": {"multiplier": B.EVENT_MULTIPLIER}}}))
    (results / "DT-018_EVENT_MULTIPLIERS_A5.json").write_text(
        json.dumps({"doses": {"0.01": {"multiplier": B.EVENT_MULTIPLIER}}}))
    return repo


def test_frozen_grid_is_only_selected_dose(tmp_path):
    tree = make_frozen_tree(tmp_path)
    cells = B.planned_cells(tree / "artifacts")
    assert len(cells) == 15
    assert {cell["lambda"] for cell in cells} == {0.01}
    assert {cell["arm"] for cell in cells} == set(B.ARMS)
    assert all("0.03" not in cell["run_name"] for cell in cells)


def test_frozen_inventory_detects_checkpoint_mutation(tmp_path, monkeypatch):
    tree = make_frozen_tree(tmp_path)
    repo = make_repo(tmp_path, tree)
    monkeypatch.setattr(B, "STAGE_A_SHA256", B.sha256(repo / "results/DT-018_STAGE_A.json"))
    monkeypatch.setattr(B, "SIMPLE_ICD_WHEEL_SHA256", B.sha256(B.dependency_wheel(tree)))
    inventory = B.build_frozen_inventory(tree, repo)
    assert inventory["checkpoint_count"] == 15 and inventory["PASS"]
    path = tmp_path / "frozen.json"
    B.write_json(path, inventory)
    assert B.verify_frozen_inventory(tree, path)["checkpoints"] == 15
    weight = Path(inventory["cells"][0]["checkpoint"]) / "weights.safetensors"
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint content changed"):
        B.verify_frozen_inventory(tree, path, full=True)


def test_event_weight_multiplier_is_checked():
    good = config("event_weight")
    B.verify_arm_configuration("event_weight", good)
    good["event_weight"] = 53.804996
    with pytest.raises(ValueError, match="event-weight configuration"):
        B.verify_arm_configuration("event_weight", good)


def test_inventory_rejects_wrong_stage_a_selection(tmp_path, monkeypatch):
    tree = make_frozen_tree(tmp_path)
    repo = make_repo(tmp_path, tree, selected=0.03)
    monkeypatch.setattr(B, "STAGE_A_SHA256", B.sha256(repo / "results/DT-018_STAGE_A.json"))
    with pytest.raises(ValueError, match="selection is not"):
        B.build_frozen_inventory(tree, repo)


def test_public_inventory_replaces_protected_paths(tmp_path, monkeypatch):
    tree = make_frozen_tree(tmp_path)
    repo = make_repo(tmp_path, tree)
    monkeypatch.setattr(B, "STAGE_A_SHA256", B.sha256(repo / "results/DT-018_STAGE_A.json"))
    monkeypatch.setattr(B, "SIMPLE_ICD_WHEEL_SHA256", B.sha256(B.dependency_wheel(tree)))
    inventory = B.build_frozen_inventory(tree, repo)
    public = B.public_inventory(inventory, tree)
    text = json.dumps(public)
    assert str(tmp_path) not in text
    assert "/scratch/$USER/dt018/tree" in text
    assert public["stage_a_aggregate_sha256"] == inventory["stage_a_aggregate_sha256"]
    with pytest.raises(ValueError, match="protected path"):
        B.public_inventory({"unexpected": "/private/example"}, tree)


def test_compute_estimate_and_budget_guard():
    estimate = B.estimate()
    assert estimate["within_cap"]
    assert estimate["stage_b_allocation_gpu_hours"] == 101
    assert estimate["stage_b_planning_bound_gpu_hours"] == 116.15
    assert estimate["new_lambda_gpu_hours"] == estimate["new_lambda_cost_usd"] == 0
    assert not B.estimate(stage_b_used_gpu_hours=150)["within_cap"]


def test_quality_selection_is_order_fixed_and_outcome_independent():
    rows = [{"example_id": f"n{i}", "score": i / 10} for i in range(6)]
    records = {f"n{i}": {"answer_valid": i != 1, "think_closed": True, "degenerate": False,
                         "score": 100 - i} for i in range(6)}
    selected, counts = C.quality_selection(rows, records, 3)
    assert [row["example_id"] for row in selected] == ["n0", "n2", "n3"]
    assert counts["quality_excluded"] == 1
    assert counts["quality_passing"] == 5
    assert counts["quality_passing_not_selected"] == 2
    reversed_scores = {key: {**record, "score": -record["score"]} for key, record in records.items()}
    assert C.quality_selection(rows, reversed_scores, 3)[0] == selected


def test_hash_manifest_roundtrip_and_mutation(tmp_path):
    source = tmp_path / "source"
    source.write_text("synthetic")
    hashes = tmp_path / "inputs.sha256"
    C.write_hash_manifest([source], hashes)
    assert C.verify_hash_manifest(hashes) == 1
    source.write_text("changed")
    with pytest.raises(ValueError, match="hash verification failed"):
        C.verify_hash_manifest(hashes)


def test_seal_candidates_uses_raw_source_exclusions(tmp_path):
    source = tmp_path / "source"
    candidate = tmp_path / "candidate"
    source.mkdir()
    candidate.mkdir()
    protected = tmp_path / "protected"
    protected.write_text("synthetic")
    C.write_hash_manifest([protected], source / "exclusion_inputs.sha256")
    example = candidate / "n0"
    example.mkdir()
    prompt = b"synthetic prompt"
    (example / "prompt.txt").write_bytes(prompt)
    (example / "note.txt").write_text("synthetic note")
    (example / "spans.json").write_text("{}")
    import hashlib
    row = {"example_id": "n0", "prompt_sha256": hashlib.sha256(prompt).hexdigest()[:16]}
    (candidate / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    (candidate / "inventory.json").write_text("[]")
    (candidate / "retrieval.json").write_text("{}")
    screen = tmp_path / "screen.json"
    screen.write_text(json.dumps({"candidate_notes": 1, "hashes": {}}))
    C.seal_candidates(SimpleNamespace(candidate=candidate, source=source, candidates=1, screen=screen))
    assert (candidate / "exclusion_inputs.sha256").is_file()
    assert C.verify_hash_manifest(candidate / "cohort_inputs.sha256") == 7
    assert json.loads(screen.read_text())["sealed"] is True


def test_prior_exclusions_use_actual_493_training_notes(tmp_path):
    dtk = tmp_path / "dtk"
    val = tmp_path / "val"
    traces = tmp_path / "traces"
    targets = tmp_path / "targets"
    for path in (dtk, val, traces, targets):
        path.mkdir()
    rows = []
    for i in range(500):
        example = f"train{i}"
        rows.append({"example_id": example, "split": "train", "subject_id": i, "gold": []})
        if i < 493:
            (targets / f"{example}.pt").touch()
            directory = traces / "examples" / example
            directory.mkdir(parents=True)
            (directory / "record.json").write_text(
                json.dumps({"answer_valid": True, "think_closed": True, "degenerate": False}))
    for i in range(150):
        rows.append({"example_id": f"test{i}", "split": "test", "subject_id": 10000 + i, "gold": []})
    (dtk / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    val_rows = [{"example_id": f"val{i}", "note_id": f"v{i}", "gold": []} for i in range(100)]
    (val / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in val_rows))
    prior = C.prior_exclusions(dtk, val, targets, traces,
                               {f"v{i}": 20000 + i for i in range(100)})
    assert prior["counts"] == {"training": 493, "validation": 100, "current_test": 150}
    assert len(prior["all_subjects"]) == 743
    assert not ({i for i in range(493)} & {10000 + i for i in range(150)})


def test_submission_commands_are_bounded_and_chained(tmp_path):
    tree = tmp_path / "root/tree"
    lock = tmp_path / "lock.json"
    commands = {phase: SUBMIT.submission(phase, tree, lock, "123") for phase in SUBMIT.PHASES}
    assert sum(SUBMIT.ALLOCATION.values()) == 101
    assert "--array=0-14%2" in commands["cells"]
    assert "--dependency=afterok:123" in commands["teacher"]
    assert any("stage_b_teacher.sbatch" in part for part in commands["teacher-smoke"])
    assert any("stage_b_cell.sbatch" in part for part in commands["cells"])
    assert "LIMIT=1" in commands["teacher-smoke"][-2]
    assert "LIMIT=0" in commands["cells"][-2]


def test_cell_uses_frozen_rankings_and_isolated_outputs(tmp_path):
    tree = tmp_path / "tree"
    cell = {"run_name": B.run_name("full", 0), "checkpoint": str(tmp_path / "final"),
            "rankings": str(tmp_path / "rankings.json")}
    calls = []

    def fake_run(command, env, cwd=CELL.ROOT):
        calls.append((command, env.copy()))
        if command[1].endswith("dt_eval_body.sh"):
            out = tree / "artifacts/DT-018B/eval" / cell["run_name"]
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps({"n": 1, "split": "test"}))
            (out / "predictions.jsonl").write_text("{}\n")
        elif command[1].endswith("hd001_multilane.sbatch"):
            out = tree / "artifacts" / env["OUT_NAME"] / "note"
            out.mkdir(parents=True, exist_ok=True)
            (out / "pass2.done").touch()
        elif command[1].endswith("hd001_knockin_readout.aicr.sbatch"):
            out = tree / "artifacts" / env["OUT_NAME"]
            (out / "faithfulness2.json").write_text("{}")

    original = CELL.run
    CELL.run = fake_run
    try:
        assert CELL.evaluation(tree, cell, 1) == 1
        assert CELL.intervention(tree, cell, 1) == 1
    finally:
        CELL.run = original
    m4 = next(env for command, env in calls if command[1].endswith("hd001_multilane.sbatch"))
    assert m4["OUT_NAME"].startswith("DT-018B/M6-")
    assert m4["EXTRA_ARGS"] == f"--sets {cell['rankings']} --no-attr --bins 8,40"
    assert all("hd001_attribute" not in command[1] for command, _ in calls)


def test_stage_b_evaluation_loader_isolated_grid(tmp_path):
    artifacts = tmp_path / "DT-018B"
    for arm in B.ARMS:
        for seed in B.SEEDS:
            name = B.run_name(arm, seed)
            directory = artifacts / "eval" / name
            directory.mkdir(parents=True)
            rows = [{"example_id": f"n{i:03d}", "pred": ["A"], "gold": ["A"]} for i in range(150)]
            (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            (directory / "metrics.json").write_text(json.dumps(
                {"split": "test", "n": 150, "micro_f1": 1.0, "answer_valid_rate": 1.0}))
    evaluations = RB.load_evaluations(artifacts)
    assert len(evaluations) == 5
    assert sum(len(seeds) for seeds in evaluations.values()) == 15
    assert all(sorted(seeds) == [0, 1, 2] for seeds in evaluations.values())
    missing = artifacts / "eval" / B.run_name("full", 0) / "metrics.json"
    missing.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        RB.load_evaluations(artifacts)


def test_confirmation_uses_strict_non_inferiority_bound():
    contrasts = {
        "full|aattn": {"ks": {"40": {"populations": {"common": {"metrics": {"normalized": {"mean": 0.1}}}}}}},
        "full|cot": {"task": {"corpus_micro_f1": {"delta": 0.01, "ci_lo": -0.02, "ci_hi": 0.03},
                              "valid_answer_rate": {"A": 0.9, "B": 0.8}}},
    }
    confirmation = RB.confirmation_block(contrasts, 0.001)
    assert confirmation["primary"]["positive_note_bootstrap"]
    assert not confirmation["task_non_inferiority"]["pass"]
    contrasts["full|cot"]["task"]["corpus_micro_f1"]["ci_lo"] = -0.019999
    assert RB.confirmation_block(contrasts, 0.001)["task_non_inferiority"]["pass"]


def test_lock_code_set_covers_all_stage_b_components():
    files = set(B.code_files(B.ROOT))
    assert set(B.NEW_CODE) <= files
    assert "scripts/dt018/read_stage_a.py" in files
    assert "scripts/dt016/m4_audit.py" in files


def test_runtime_ledger_structure():
    runtime = json.loads((B.ROOT / "results/DT-018_STAGE_B_RUNTIME.json").read_text())
    assert runtime["selected_dose"] == 0.01
    assert isinstance(runtime["jobs"], list) and isinstance(runtime["monitors"], list)
    assert all("job_id" in job for job in runtime["jobs"])
    assert runtime["estimate"]["planning_bound_gpu_hours"] == 116.15
