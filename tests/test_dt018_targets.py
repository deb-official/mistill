import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dt018"))
sys.path.insert(0, str(ROOT / "tests"))
from build_aattn_targets import check_layout  # noqa: E402
from preflight_longest import longest_note  # noqa: E402
from rank_attention import merge_parts, select_notes  # noqa: E402
from test_dt018_aattn import events, record  # noqa: E402
from _toktoys import CharTok  # noqa: E402


def test_target_layout_uses_corrected_keys_and_zero_write():
    prompt, own, offsets = events(CharTok(), "char")
    stored = record(prompt, own, offsets)
    built = copy.deepcopy(stored)
    assert check_layout(stored, built)
    built["phases"]["P2"]["c"][0] = 1.0
    with pytest.raises(ValueError, match="write scalars"):
        check_layout(stored, built)
    built = copy.deepcopy(stored)
    built["phases"]["P2"]["rows"][0] = (built["phases"]["P2"]["rows"][0][0] + 1,) + tuple(built["phases"]["P2"]["rows"][0][1:])
    with pytest.raises(ValueError):
        check_layout(stored, built)


def part(index):
    kinds = ("P1", "P2", "P2C")
    return {"format": "dt018_attention_rank_part_v1", "side": "student", "task": "icd", "model": "student",
            "model_config_sha256": "a", "teacher_tokenizer": "t", "student_tokenizer": "s", "data": "d",
            "manifest_sha256": "b", "traces": "tr", "split": "val", "teacher_thinking": True,
            "student_thinking": False, "seed": 0, "window": 8, "limit": 0, "n_layers": 2, "n_heads": 2,
            "rule": "mass", "notes": 1, "empty_notes": 0, "matched_events": 3, "seconds": 2.0,
            "counts": {kind: 2 for kind in kinds}, "shard": f"{index}/2",
            "sums": {kind: (torch.ones(2, 2, dtype=torch.float64) * (index + 1)).tolist() for kind in kinds}}


def test_longest_note_selection_is_internal_and_deterministic(tmp_path, monkeypatch):
    import preflight_longest as preflight
    monkeypatch.setattr(preflight, "chat_prefix", lambda tok, prompt, thinking: prompt)
    class Tok:
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=list(range(len(text))))
    items = []
    for name, prompt, trace in (("short", "ab", "cde"), ("long", "abcd", "efghijk")):
        (tmp_path / f"{name}.prompt").write_text(prompt)
        (tmp_path / f"{name}.trace").write_text(trace)
        items.append({"example_id": name, "prompt": tmp_path / f"{name}.prompt", "trace": tmp_path / f"{name}.trace"})
    n_tokens, selected = longest_note(items, Tok())
    assert n_tokens == 11 and selected["example_id"] == "long"


def test_longest_preflight_emits_only_aggregate_checks(tmp_path, monkeypatch, capsys):
    import preflight_longest as preflight
    from transformers import AutoTokenizer
    monkeypatch.setenv("MISTILL_DURABLE", str(tmp_path))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda path: object())
    monkeypatch.setattr(preflight, "load_corpus", lambda *args, **kwargs: [object()] * 493)
    monkeypatch.setattr(preflight, "longest_note", lambda items, tok: (123, {"example_id": "synthetic-longest"}))
    monkeypatch.setattr(preflight, "max_len", lambda *args: 4096)
    observed = {}
    def run_cell(command, env, check):
        observed.update(env)
        run = tmp_path / "artifacts/DT-018/runs/longest-smoke"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"n_examples": 1, "target_key": "nearmiss", "heads": "attn_mass",
                                                       "terms": "attn", "student_head_sets": "", "student_locus_sets": "",
                                                       "bf16_params": False}))
        (run / "done").write_text(json.dumps({"steps": 1, "seconds": 12.0}))
        (run / "metrics.jsonl").write_text(json.dumps({"loss": 1.0, "ce": 0.5, "kl": 0.2, "P1": 0.1, "P2": 0.1,
                                                        "peak_gib": 42.0}) + "\n")
    monkeypatch.setattr(preflight.subprocess, "run", run_cell)
    out = tmp_path / "preflight.json"
    assert preflight.main(["--student", "student", "--data", "data", "--traces", "traces", "--targets", "targets",
                           "--mech-targets", "aattn", "--pool-file", "pools", "--lock", "lock",
                           "--run-name", "longest-smoke", "--out", str(out)]) == 0
    assert observed["ONLY"] == "synthetic-longest" and observed["SMOKE_RUN_NAME"] == "longest-smoke"
    result = json.loads(out.read_text())
    assert result["PASS"] and result["selected_note_tokens"] == 123 and result["peak_gib"] == 42.0
    assert "synthetic-longest" not in out.read_text() and "synthetic-longest" not in capsys.readouterr().out


def test_attention_rank_selection_matches_established_trace_protocol(tmp_path):
    import json
    data, traces = tmp_path / "data", tmp_path / "traces"
    data.mkdir()
    rows = [{"example_id": f"synthetic-{index}"} for index in range(3)]
    (data / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for index in range(2):
        note = traces / "examples" / f"synthetic-{index}"
        note.mkdir(parents=True)
        (note / "trace.txt").write_text("synthetic")
        (note / "record.json").write_text(json.dumps({"answer_valid": False, "think_closed": False, "degenerate": True}))
    assert [row["example_id"] for row in select_notes(data, traces)] == ["synthetic-0", "synthetic-1"]
    assert [row["example_id"] for row in select_notes(data, traces, limit=2, shard="1/2")] == ["synthetic-1"]
    with pytest.raises(ValueError, match="no validation traces"):
        select_notes(data, traces, split="test")


def test_rank_merge_requires_complete_matching_shards():
    merged = merge_parts([part(0), part(1)])
    assert merged["notes"] == 2 and merged["counts"]["P1"] == 4
    assert merged["ranking"]["P1"] == ["L0H0", "L0H1", "L1H0", "L1H1"]
    with pytest.raises(ValueError, match="incomplete"):
        merge_parts([part(0)])
    changed = part(1)
    changed["window"] = 4
    with pytest.raises(ValueError, match="window"):
        merge_parts([part(0), changed])
    empty, empty_second = part(0), part(1)
    empty["notes"] = empty_second["notes"] = 0
    with pytest.raises(ValueError, match="no notes"):
        merge_parts([empty, empty_second])


def test_attention_only_targets_run_forward(monkeypatch):
    import precompute_targets as PT
    from mistill import mech as M
    from mistill import targets as TG
    from mistill.tasks import get_task
    calls = []
    class Inner:
        def __call__(self, x):
            calls.append(tuple(x.shape))
            return SimpleNamespace(last_hidden_state=torch.zeros(1, 3, 2))
    class Capture:
        def __init__(self, *args, **kwargs):
            pass
        @contextmanager
        def capturing(self):
            yield self
    class ForbiddenTap:
        def __init__(self, *args):
            raise AssertionError("write tap created for attention-only targets")
    event = M.MechEvent("P2", "X", 0, 0, 1, 1, [], {})
    plan = TG.MechPlan([event], {"P1": [], "P2": [TG.Row(1, "P2", 0, 0)]})
    monkeypatch.setattr(PT, "encode_sequence", lambda *args: ([0, 1, 2], 1, [(0, 1), (1, 2), (2, 3)], "pt"))
    monkeypatch.setattr(PT.TG, "canonical_offsets", lambda *args: [(0, 1), (1, 2), (2, 3)])
    monkeypatch.setattr(PT, "token_bucket", lambda *args: [0, 0, 0])
    monkeypatch.setattr(PT.TG, "build_plan", lambda *args, **kwargs: plan)
    monkeypatch.setattr(PT, "AttentionCapture", Capture)
    monkeypatch.setattr(PT.TG, "WriteTap", ForbiddenTap)
    def phase_targets(plan_, phase, *args, **kwargs):
        assert kwargs["terms"] == ("attn",)
        if not plan_.rows[phase]:
            return None
        return M.PhaseTargets(p=torch.zeros(1, 8), m=torch.zeros(1), c=torch.zeros(1))
    monkeypatch.setattr(PT.TG, "phase_targets", phase_targets)
    spec = get_task("icd").spec
    task = SimpleNamespace(spec=spec, build_buckets=lambda *args: [], example_context=lambda *args: None,
                           extract_events=lambda *args, **kwargs: ([], {}), teacher_events=lambda *args, **kwargs: [])
    model = SimpleNamespace(model=Inner(), lm_head=torch.nn.Linear(2, 2), device=torch.device("cpu"))
    tok = lambda *args, **kwargs: {"offset_mapping": [(0, 1)]}
    args = SimpleNamespace(thinking=False, site="", seed=0, window=8)
    rec = PT.mech_targets_for(model, tok, "p", "t", [], None, args, {}, [], {}, 1,
                              task=task, ex="synthetic", terms=("attn",))
    assert calls == [(1, 3)] and set(rec["phases"]) == {"P2"}
