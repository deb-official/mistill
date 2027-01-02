"""DT-013 (PLAN/DT-013-MCD.md): MCD's circuit loss inside our trainer, on tiny random-init Qwen3 models (CPU, no
weights, no data).

What is checked:
  - the vendored numerical code matches upstream commit 2fcdac0, with one documented public docstring redaction;
  - the MLP tap records what upstream's return_mlp_io records (the MLP's argument and return value);
  - our per-sequence wrapper gives exactly the vendored AttributionLoss.forward value (same random projections);
  - the loss is finite and backpropagates, under gradient checkpointing as in training, and reaches the student
    only through the embeddings and layer 0 (MCD's gradient path; the plan's §2 "what the code does");
  - the rejected half's short-circuit pass leaves later forwards / backwards of the checkpointed model intact;
  - the streaming transcoder trainer follows upstream's accumulation and learns;
  - stage 1 + stage 2 run end to end in dry-run mode (both position modes, the retrain, resume) and write the
    run-directory format the own-heads chain reads.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt013")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import mcd_adapter as A  # noqa: E402
import mcd_stage1 as S1  # noqa: E402

L, TM = A.vendored()


def _transcoders(dt, ds, nf, seed=0):
    torch.manual_seed(seed)
    return {k: A.new_transcoder(TM, d, nf, torch.float32, "cpu") for k, d in (("tf", dt), ("tl", dt), ("sf", ds), ("sl", ds))}


def _ids(n, vocab=97, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (1, n), generator=g)


def test_vendored_files_are_upstream():
    assert all(A.check_vendored().values())


def test_tap_records_mlp_argument_and_return():
    _, S = S1.tiny_pair()
    S.eval()
    inner = S.model
    x = _ids(30)
    with torch.no_grad(), A.tap_mlp(inner, [0, 2], outputs=True) as cap:
        inner(x)
    for l in (0, 2):
        mlp = inner.layers[l].mlp
        assert cap[l]["input"].shape == (1, 30, S.config.hidden_size)
        assert torch.allclose(mlp(cap[l]["input"]), cap[l]["output"], atol=1e-6)
    rows = torch.tensor([3, 7, 29])
    with torch.no_grad(), A.tap_mlp(inner, [0], rows=rows) as cap_r:
        inner(x)
    assert torch.equal(cap_r[0]["input"][0], cap[0]["input"][0, rows])
    # upstream's mlp_input is post_attention_layernorm(residual after attention); recompute it by hand for layer 0
    with torch.no_grad():
        lay = inner.layers[0]
        h = inner.embed_tokens(x)
        pos = torch.arange(30)[None]
        pe = inner.rotary_emb(h, pos)
        causal = torch.full((30, 30), float("-inf")).triu(1)[None, None]
        a, _ = lay.self_attn(lay.input_layernorm(h), position_embeddings=pe, attention_mask=causal)
        want = lay.post_attention_layernorm(h + a)
    assert torch.allclose(want, cap[0]["input"], atol=1e-5)


def test_wrapper_equals_vendored_attribution_loss():
    tcs = _transcoders(24, 16, 32)
    Ct, Cs = A.cross_layer_contrib(tcs["tf"], tcs["tl"]), A.cross_layer_contrib(tcs["sf"], tcs["sl"])
    S = 20
    tin, sin = torch.randn(1, S, 24), torch.randn(1, S, 16)
    mask = torch.zeros(1, S, dtype=torch.bool); mask[0, 5:17] = True
    fn = L.AttributionLoss(attribution_top_k=8, num_projections=8, num_swd_iterations=4, device="cpu")
    torch.manual_seed(1)
    ref = fn({"input": tin}, {"input": tin}, {"input": sin}, {"input": sin}, Ct, Cs,
             {"first": tcs["tf"], "last": tcs["tl"]}, {"first": tcs["sf"], "last": tcs["sl"]}, answer_mask=mask)
    cl = A.CircuitLoss(L, tcs["tf"], tcs["sf"], Ct, Cs, top_k=8, device="cpu")
    rows = torch.arange(5, 17)
    torch.manual_seed(1)
    ours = cl.sequence(tin[0, rows], sin[0, rows], n_answer=12)
    assert ref.item() > 0 and torch.equal(ref, ours.value)


def test_upstream_truncates_to_512_and_divides_by_all_answer_tokens():
    tcs = _transcoders(8, 8, 16)
    Ct, Cs = A.cross_layer_contrib(tcs["tf"], tcs["tl"]), A.cross_layer_contrib(tcs["sf"], tcs["sl"])
    S = 600
    tin, sin = torch.randn(1, S, 8), torch.randn(1, S, 8)
    mask = torch.ones(1, S, dtype=torch.bool)
    fn = L.AttributionLoss(attribution_top_k=4, num_projections=2, num_swd_iterations=1, device="cpu")
    torch.manual_seed(3)
    ref = fn({"input": tin}, {"input": tin}, {"input": sin}, {"input": sin}, Ct, Cs,
             {"first": tcs["tf"], "last": tcs["tl"]}, {"first": tcs["sf"], "last": tcs["sl"]}, answer_mask=mask)
    cl = A.CircuitLoss(L, tcs["tf"], tcs["sf"], Ct, Cs, top_k=4, num_projections=2, num_swd_iterations=1, device="cpu")
    rows = A.first_answer_rows(0, S)
    assert rows.numel() == 512
    torch.manual_seed(3)
    ours = cl.sequence(tin[0, rows], sin[0, rows], n_answer=S)
    assert torch.allclose(ref, ours.value, rtol=1e-6)


def _student_mcd_loss(S, x, rows, tcs, ckpt):
    S.train()
    if ckpt:
        S.gradient_checkpointing_enable()
    else:
        S.gradient_checkpointing_disable()
    S.zero_grad(set_to_none=True)
    inner = S.model
    with A.tap_mlp(inner, [0], rows=rows) as cap:
        out = inner(x)
    s_x0 = cap[0]["input"][0]
    assert s_x0.requires_grad
    t_x0 = torch.randn(rows.numel(), tcs["tf"].cfg.d_in, generator=torch.Generator().manual_seed(5))
    cl = A.CircuitLoss(L, tcs["tf"], tcs["sf"], A.cross_layer_contrib(tcs["tf"], tcs["tl"]),
                       A.cross_layer_contrib(tcs["sf"], tcs["sl"]), top_k=8, device="cpu")
    torch.manual_seed(11)
    v = cl.sequence(t_x0, s_x0, n_answer=x.shape[1]).value
    (1e5 * v + 0.0 * out.last_hidden_state.sum()).backward()
    return v, {n: (p.grad.clone() if p.grad is not None else None) for n, p in S.named_parameters()}


@pytest.mark.parametrize("ckpt", [False, True])
def test_loss_finite_backprops_and_reaches_only_layer0(ckpt):
    T_, S = S1.tiny_pair()
    tcs = _transcoders(T_.config.hidden_size, S.config.hidden_size, 64)
    x = _ids(40)
    rows = torch.arange(10, 40)
    v, g = _student_mcd_loss(S, x, rows, tcs, ckpt)
    assert torch.isfinite(v) and v.item() > 0
    nz = lambda n: g[n] is not None and g[n].abs().sum().item() > 0    # noqa: E731
    assert nz("model.embed_tokens.weight")
    assert nz("model.layers.0.self_attn.q_proj.weight") and nz("model.layers.0.post_attention_layernorm.weight")
    assert not nz("model.layers.0.mlp.up_proj.weight")                  # the MLP's input, not its weights
    for n in g:
        if n.startswith("model.layers.") and not n.startswith("model.layers.0."):
            assert not nz(n), n
    assert not nz("model.norm.weight")


def test_checkpointing_does_not_change_the_gradient():
    T_, S = S1.tiny_pair()
    tcs = _transcoders(T_.config.hidden_size, S.config.hidden_size, 64)
    x, rows = _ids(40), torch.arange(10, 40)
    v0, g0 = _student_mcd_loss(S, x, rows, tcs, False)
    v1, g1 = _student_mcd_loss(S, x, rows, tcs, True)
    assert torch.equal(v0, v1)
    for n in g0:
        if g0[n] is not None:
            assert torch.allclose(g0[n], g1[n], atol=1e-6), n


def test_short_circuit_layer0_pass_under_checkpointing():
    T_, S = S1.tiny_pair()
    S.train(); S.gradient_checkpointing_enable()
    inner = S.model
    x = _ids(50, seed=2)
    rows = torch.arange(20, 35)
    s_x0 = A.layer0_input(inner, x, rows)
    with A.tap_mlp(inner, [0], rows=rows) as cap:
        out = inner(x)
    assert torch.allclose(s_x0, cap[0]["input"][0], atol=1e-6)        # same values as from the full forward
    (s_x0.square().sum() + out.last_hidden_state.square().mean()).backward()   # no CheckpointError afterwards
    assert S.model.layers[0].gradient_checkpointing                    # restored
    assert S.model.embed_tokens.weight.grad is not None


def test_streaming_transcoder_trainer_accumulates_and_learns():
    torch.manual_seed(0)
    d, nf = 16, 32
    W = torch.randn(d, d) / d ** 0.5
    tc = A.new_transcoder(TM, d, nf, torch.float32, "cpu")
    tr = A.StreamingTranscoderTrainer(TM, tc)
    xe = torch.randn(256, d)
    err = lambda: (tc(xe) - xe @ W).square().mean().item()              # noqa: E731
    first = err()
    for i in range(202):
        xin = torch.randn(64, d)
        tr.feed(xin, xin @ W)
    assert tr.updates == 202 // A.hp("transcoder_grad_accum") and tr.n == 202   # leftover accumulation is not stepped
    assert err() < 0.5 * first
    tr.finish()
    assert not any(p.requires_grad for p in tc.parameters())


def test_positions():
    r = A.first_answer_rows(100, 2000)
    assert r[0].item() == 100 and r.numel() == 512
    assert A.first_answer_rows(100, 30).numel() == 30
    ev = [{"kind": "P1", "q": 105}, {"kind": "P2C", "q": 103}, {"kind": "NULL", "q": 104}, {"kind": "P2", "q": 99},
          {"kind": "P2", "q": 105}, {"kind": "P2", "q": 200}]
    assert A.event_rows(ev, 100, 50).tolist() == [103, 105]
    t_off = torch.tensor([[0, 3], [3, 5], [5, 9], [9, 10]])
    s_starts = torch.tensor([0, 2, 4, 8])
    assert A.char_map_rows(torch.tensor([0, 1, 2, 3]), t_off, s_starts).tolist() == [0, 1, 2, 3]
    assert A.warmup_factor(0, 6) == 0.0 and A.warmup_factor(3, 6) == 0.5 and A.warmup_factor(9, 6) == 1.0


@pytest.mark.parametrize("positions", ["first512", "events"])
def test_dry_run_end_to_end(tmp_path, positions):
    import train_mcd
    out = tmp_path / positions
    argv = ["--dry-run", "--out", str(out), "--global-batch", "2", "--log-every", "1", "--mcd-positions", positions,
            "--mcd-retrain-interval", "4", "--mcd-retrain-samples", "2"]
    assert train_mcd.main(argv) == 0
    assert (out / "done").exists() and (out / "final" / "config.json").exists() and (out / "mcd_student_transcoders.pt").exists()
    recs = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(recs) == 6 and all(torch.isfinite(torch.tensor(r["loss"])) for r in recs)
    assert all(r["mcd"] > 0 and r["mcd_none"] == 0 for r in recs)
    assert recs[0]["mcd_w"] == 0.0 and recs[-1]["mcd_w"] > 0           # the circuit term's warm-up starts at 0
    assert recs[-1]["mcd_retrains"] == 2
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["dt013"]["vendored_ok"] and cfg["mcd_positions"] == positions
    assert json.loads((out / "done").read_text())["mcd_retrains"] == 2


def test_dry_run_resume_is_exact(tmp_path):
    import train_mcd
    base = ["--dry-run", "--global-batch", "2", "--log-every", "1", "--mcd-retrain-interval", "4", "--mcd-retrain-samples", "2"]
    a, b = tmp_path / "a", tmp_path / "b"
    assert train_mcd.main(base + ["--out", str(a)]) == 0
    assert train_mcd.main(base + ["--out", str(b), "--ckpt-every", "2", "--stop-after", "1e-9"]) == 0  # checkpoint at once, exit
    assert not (b / "done").exists() and (b / "checkpoint.pt").exists()
    assert train_mcd.main(base + ["--out", str(b)]) == 0
    from safetensors.torch import load_file
    wa, wb = load_file(a / "final" / "model.safetensors"), load_file(b / "final" / "model.safetensors")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


# ---------------------------------------------------------------- smoke fixes (job 2206654)
def test_check_only_rejects_untrainable_ids():
    items = [{"example_id": "a"}, {"example_id": "b"}]
    A.check_only(["a", "b", ""], items)                      # all trainable: fine
    A.check_only([""], items)                                # no --only: fine
    with pytest.raises(ValueError, match="1 of 3"):
        A.check_only(["a", "b", "z"], items)
    with pytest.raises(ValueError, match="1 of 1"):
        A.check_only(["z"], [])                              # the mech arm's failure in 2206654: now named, not bare


def test_smoke_pick_ranks_only_eligible_notes():
    import smoke_pick as SP
    sizes = {f"n{i}": 1000 - i for i in range(20)}
    sizes["big_other_split"] = 10 ** 6                      # the largest file is not eligible
    eligible = [f"n{i}" for i in range(20) if i != 1]
    longest, med = SP.pick(sizes, eligible, 5, 3)
    assert longest == ["n0", "n2", "n3", "n4", "n5"]
    assert "big_other_split" not in longest + med and not set(longest) & set(med)
    rest = [f"n{i}" for i in range(6, 20)]                   # 14 left; median window of 3 around index 7
    assert med == rest[6:9]
    assert SP.pick(sizes, [], 5, 3) == ([], [])


# ---------------------------------------------------------------- the lock's launch checks
def _ref_cfg():
    return {"student": "/work/x/mistill/models/Qwen3-4B", "teacher": "/work/x/mistill/models/Qwen3-14B", "arm": "vanilla",
            "lr": 1e-05, "global_batch": 8, "bf16_params": True, "seed": 0, "stop_after": 13500.0, "student_traces": "",
            "d2_beta": 1.0, "teacher_device": "", "n_examples": 493, "n_skipped": 0, "example_ids": ["a", "b", "c"],
            "out": "/work/x/mistill/artifacts/DT-001/runs/ref", "started": "t0", "torch": "2.11"}


def test_config_diff_allows_only_seed_mcd_and_paths():
    import config_diff as CD
    defaults = CD.parser_defaults(str(ROOT / "scripts" / "train_student.py"))
    ref = _ref_cfg()
    run = {k: v for k, v in ref.items() if k not in ("student_traces", "d2_beta", "teacher_device")}   # options train_mcd lacks
    run.update(seed=2, stop_after=39600.0, out="/scratch/USER/dt013/run", started="t1", student="/projects/Y/mistill/models/Qwen3-4B",
               mcd_alpha=1e5, mcd_positions="first512", mcd_alpha_lenmatch=0.0, config_only=False, dt013={"x": 1}, pools=[1])
    assert CD.diff(ref, run, defaults) == []
    for k, v in (("lr", 2e-5), ("bf16_params", False), ("example_ids", ["a", "c", "b"]), ("n_examples", 492),
                 ("student", "/work/x/mistill/models/Qwen3-8B")):
        bad = CD.diff(ref, {**run, k: v}, defaults)
        assert len(bad) == 1 and bad[0].startswith(k), (k, bad)
    assert CD.diff(ref, {**run, "event_weight": 3.0}, defaults)          # a recipe option off its default: refused
    assert CD.diff({**ref, "d2_beta": 0.5}, run, defaults)               # the reference used an option train_mcd lacks


def test_lenmatch_scales_the_term_and_config_only_stops(tmp_path):
    import train_mcd
    base = ["--dry-run", "--global-batch", "2", "--log-every", "1", "--mcd-warmup", "0", "--epochs", "1",
            "--mcd-retrain-interval", "0"]
    assert train_mcd.main(base + ["--out", str(tmp_path / "plain")]) == 0
    assert train_mcd.main(base + ["--out", str(tmp_path / "lm"), "--mcd-alpha-lenmatch", "500"]) == 0
    a = [json.loads(l) for l in (tmp_path / "plain" / "metrics.jsonl").read_text().splitlines()]
    b = [json.loads(l) for l in (tmp_path / "lm" / "metrics.jsonl").read_text().splitlines()]
    # synthetic traces are 30-90 tokens, so the factor n_trace / 500 is in [0.06, 0.18] on every note
    assert all(0.05 < y["mcd"] / x["mcd"] < 0.19 for x, y in zip(a, b))
    c = tmp_path / "cfg"
    assert train_mcd.main(base + ["--out", str(c), "--config-only"]) == 0
    assert (c / "config.json").exists() and not (c / "metrics.jsonl").exists() and not (c / "done").exists()
    assert json.loads((c / "config.json").read_text())["n_skipped"] == 0
