"""DT-013 (PLAN/DT-013-MCD.md): Meta Circuit Distillation run from its official code inside our trainer.

MCD = "Circuit-Level Knowledge Distillation for Large Language Models" (Luo, Wang, He, Wei; NeurIPS 2026), official
code github.com/luoyashuo/meta_circuit_distillation at commit 2fcdac0 (Apache-2.0). Its two numerical modules are
vendored under third_party/mcd/ (TranscoderSAE in transcoder_model.py; sliced_wasserstein_distance and
AttributionLoss in losses.py). The public tree changes one transcoder_model.py docstring to withhold a provider name;
its numerical code and losses.py are byte-identical to upstream. This file holds only the glue that upstream's accelerate / HF-Trainer harness
provided, each piece re-expressed for one process, micro-batch 1 and our sequences, with the upstream lines it
mirrors. What upstream computes, as read from the code (the plan's section 2 lists where it differs from the paper):

  stage 1  four transcoders, one per (model, layer) for layers 0 and L-1 of teacher and student: a LINEAR map
           MLP-input -> n_features -> MLP-output (encode has no nonlinearity, l1 = 0 in the MCD config), trained
           one sequence per step on every token's MLP I/O with a per-token-normalised MSE (TranscoderSAE.compute_loss)
  cache    C = W_dec(first) @ W_enc(last), (n_features, n_features), per model, detached (models.py
           update_cross_layer_contrib_cache)
  loss     for each answer token t (labels != -100; the first 512 only, losses.py max_answer_len): teacher
           A_T = z_T(t)[:, None] * C_T with z_T = teacher first-layer transcoder features of the teacher's layer-0
           MLP input; its top-K (K = 64) entries are kept and the SAME flat indices are read from the student's
           A_S = z_S(t)[:, None] * C_S; both K-vectors are softmaxed (temperature 1) and compared by
           sliced_wasserstein_distance on (1, K) tensors (8 projections x 4 iterations); per sequence the token
           losses are averaged, then divided by the sequence's answer-token count (all of them, not the 512)
  total    CE (+ the KD term) + alpha * warmup * loss, alpha = 1e5; the circuit loss is the mean of the chosen
           (teacher-response) and rejected (student-response) sequences' values when both exist
  stage 2  student transcoders frozen, retrained every 500 micro-batches for 256 samples on the upcoming data;
           teacher transcoders fixed. The gradient reaches the student only through z_S at layer 0 (C_S is a
           detached buffer and the last-layer features never enter the loss), i.e. through the embeddings and
           layer 0's attention and norms.

Nothing here reads data: callers pass tensors.
"""
from __future__ import annotations

import contextlib
import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = {"repo": "https://github.com/luoyashuo/meta_circuit_distillation",
            "commit": "2fcdac0856b7cec23cb3e09d92c841680f098657",
            "sha256": {"transcoder_model.py": "d46b08e7db6af8823aaddbf2445836528a5a8a322b95b37298d5a15c7e8d0cac",
                       "losses.py": "280576cbb9a1a7c6bbfdab0ab6dcd50a75a3aad1e54687a8e0e76f848759022d"},
            "public_sha256": {"transcoder_model.py": "bce22202ca39ef485a4e33c5bdedf1674a06fc69cf5f8a340504f48359f7b3cd"}}

# MCD's own hyperparameters. "yaml" = configs/sft_mcd/mcd_qwen3_1_7b_qwen3_8b.yaml (the only MCD config released);
# "default" = a dataclass default the yaml leaves unset (config.py / trainer.py); "code" = hard-coded.
MCD_HPARAMS = {
    "n_features": (4096, "yaml transcoder.n_features"),
    "l1_coefficient": (0.0, "yaml transcoder.l1_coefficient"),
    "transcoder_lr": (2.0e-3, "yaml transcoder.transcoder_lr"),
    "transcoder_grad_accum": (4, "yaml transcoder.gradient_accumulation_steps"),
    "stage1_steps": ("1ep", "yaml transcoder.stage1_train_transcoder_train_step (one pass, one sequence per step)"),
    "transcoder_adamw": ({"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}, "default TranscoderConfig"),
    "transcoder_max_grad_norm": (1.0, "default TranscoderConfig.max_grad_norm"),
    "transcoder_schedule": ("constant", "code transcoder_trainer.py ConstantLR(factor=1.0)"),
    "top_k": (64, "yaml attribution.top_k"),
    "temperature": (1.0, "yaml attribution.temperature"),
    "alpha": (1.0e5, "yaml attribution.alpha"),
    "num_projections": (8, "yaml attribution.num_projections"),
    "num_swd_iterations": (4, "yaml attribution.num_swd_iterations"),
    "attribution_warmup_steps": (100, "yaml training.attribution_warmup_steps (= the yaml's LR warmup_steps, 100)"),
    "retrain_interval": (500, "default TranscoderConfig.stage2_retrain_student_interval (micro-batches)"),
    "retrain_samples": (256, "default TranscoderConfig.stage2_retrain_transcoder_train_step"),
    "max_answer_len": (512, "code losses.py AttributionLoss._compute_sample_attribution"),
    "layers": ("first = 0, last = L-1", "code models.py _compute_attribution_loss"),
    "seed": (307, "yaml system.seed"),
}


def hp(name):
    return MCD_HPARAMS[name][0]


# ------------------------------------------------------------------ the vendored modules
_SHIMMED: list[str] = []


def _shim_missing():
    """Register stand-ins for loguru / jaxtyping / POT when they are not installed (third_party/mcd/__init__.py)."""
    try:
        import loguru  # noqa: F401
    except ImportError:
        m = types.ModuleType("loguru")
        m.logger = logging.getLogger("mcd")
        sys.modules["loguru"] = m
        _SHIMMED.append("loguru")
    try:
        import jaxtyping  # noqa: F401
    except ImportError:
        m = types.ModuleType("jaxtyping")
        m.Float = object
        sys.modules["jaxtyping"] = m
        _SHIMMED.append("jaxtyping")
    try:
        import ot  # noqa: F401
    except ImportError:
        sys.modules["ot"] = types.ModuleType("ot")
        _SHIMMED.append("ot")


def vendored():
    """(losses, transcoder_model) from third_party/mcd, with the documented public docstring redaction."""
    _shim_missing()
    tp = str(ROOT / "third_party")
    if tp not in sys.path:
        sys.path.insert(0, tp)
    import mcd.losses as L
    import mcd.transcoder_model as TM
    return L, TM


def check_vendored():
    """sha256 against upstream or the documented public documentary derivative."""
    import hashlib
    out = {}
    for f, want in UPSTREAM["sha256"].items():
        got = hashlib.sha256((ROOT / "third_party" / "mcd" / f).read_bytes()).hexdigest()
        out[f] = got in {want, UPSTREAM.get("public_sha256", {}).get(f)}
    return out


# ------------------------------------------------------------------ MLP I/O capture
class MLPCaptureDone(Exception):
    """Raised by a short-circuit tap once the last wanted layer's MLP input is stashed (the rest of the forward is
    not needed; the repo's CaptureDone pattern, mistill.attn_capture)."""


def decoder_layers(inner):
    base = getattr(inner, "language_model", inner)
    return base.layers


@contextlib.contextmanager
def tap_mlp(inner, layers, *, outputs=False, rows=None, stop_after=None):
    """Record each listed decoder layer's MLP input (and output) during one forward pass.

    Upstream (qwen3_modeling.py Qwen3DecoderLayer.forward with return_mlp_io) records mlp_input = the
    post_attention_layernorm output, i.e. the MLP module's argument, and mlp_output = its return value; a hook on
    the stock model's `layers[l].mlp` sees exactly those two tensors, so no modified modeling file is needed and
    our YaRN configs and SmolLM3-3B load as they do in train_student.py. `rows` (a LongTensor of sequence
    positions) keeps only those positions; `stop_after` = a layer index whose MLP input ends the forward
    (MLPCaptureDone, caught here).

    The hooks only keep references; the row selection happens after the forward, outside the layer. Under
    gradient checkpointing (non-reentrant) an autograd op inside the hook would be part of the checkpointed
    region's saved tensors in the forward but not in the recompute (the hooks are gone by then), which
    checkpoint rejects. The hooks are removed on exit, so a recompute during backward runs the plain layer."""
    raw, store, handles = {}, {}, []
    layers = sorted(set(int(l) for l in layers))
    mods = decoder_layers(inner)

    def pre(l):
        def hook(mod, args):
            if l not in raw:
                raw[l] = {"input": args[0]}
            if stop_after is not None and l == stop_after:
                raise MLPCaptureDone
        return hook

    def post(l):
        def hook(mod, args, out):
            if l not in raw:
                raw[l] = {"input": args[0], "output": out}
        return hook

    for l in layers:
        m = mods[l].mlp
        handles.append(m.register_forward_hook(post(l)) if outputs else m.register_forward_pre_hook(pre(l)))
    try:
        yield store
    except MLPCaptureDone:
        pass
    finally:
        for h in handles:
            h.remove()
        for l, rec in raw.items():
            store[l] = {k: (t if rows is None else t[:, rows.to(t.device)]) for k, t in rec.items()}
        raw.clear()


@contextlib.contextmanager
def no_checkpoint(layer):
    """Gradient checkpointing off for one decoder layer (transformers >= 5: GradientCheckpointingLayer reads
    `layer.gradient_checkpointing`). A forward abandoned by an exception inside a non-reentrant checkpointed layer
    never closes that checkpoint's saved-tensor hooks (torch.utils.checkpoint resumes its generator only after the
    function returns), and every later op is then filed under the dead frame; so the short-circuit pass runs
    layer 0 un-checkpointed (one layer's activations on one prefix)."""
    had = getattr(layer, "gradient_checkpointing", None)
    if had is not None:
        layer.gradient_checkpointing = False
    try:
        yield
    finally:
        if had is not None:
            layer.gradient_checkpointing = had


def layer0_input(inner, x, rows):
    """The student's layer-0 MLP input at `rows`, with gradient, from a forward that stops there (the rejected
    sequence's half of the loss needs nothing else of that sequence)."""
    rows = rows.long()
    with no_checkpoint(decoder_layers(inner)[0]), tap_mlp(inner, [0], rows=rows, stop_after=0) as cap:
        inner(x[:, : int(rows.max()) + 1])               # causal: positions after the last row cannot matter
    return cap[0]["input"][0]


# ------------------------------------------------------------------ transcoders (stage 1 and the stage-2 retrain)
def new_transcoder(TM, d_in, n_features, dtype, device):
    """transcoder_trainer.initialize_transcoder: TranscoderSAEConfig(n_features, d_in, dtype=<model dtype>, device)."""
    return TM.TranscoderSAE(TM.TranscoderSAEConfig(n_features=n_features, d_in=d_in, dtype=dtype, device=device))


class StreamingTranscoderTrainer:
    """transcoder_trainer.TranscoderTrainer.train_transcoder_streaming (upstream L144-L589), one process.

    One SAMPLE per call: the MLP I/O of all of its non-padding tokens (chosen, then rejected, concatenated, as
    upstream does for preference data) -> TranscoderTrainStepInput -> the vendored TranscoderSAE.compute_loss ->
    loss / grad_accum backward; after every grad_accum-th sample: clip_grad_norm_(max_grad_norm), AdamW step,
    constant LR, zero_grad. A fresh optimizer per call of the upstream function (a retrain builds a new one), and
    gradients left over after the last complete accumulation are dropped, both as upstream."""

    def __init__(self, TM, transcoder, lr=None, l1=None, grad_accum=None, max_grad_norm=None):
        self.TM, self.tc = TM, transcoder
        self.l1 = hp("l1_coefficient") if l1 is None else l1
        self.ga = hp("transcoder_grad_accum") if grad_accum is None else grad_accum
        self.clip = hp("transcoder_max_grad_norm") if max_grad_norm is None else max_grad_norm
        a = hp("transcoder_adamw")
        for p in self.tc.parameters():
            p.requires_grad_(True)
        self.tc.train()
        self.opt = torch.optim.AdamW(self.tc.parameters(), lr=hp("transcoder_lr") if lr is None else lr,
                                     betas=a["betas"], eps=a["eps"], weight_decay=a["weight_decay"])
        self.opt.zero_grad()
        self.n = 0                                       # upstream local_sampling_step
        self.updates = 0

    def feed(self, mlp_in, mlp_out):
        step = self.n + 1
        with torch.enable_grad():
            loss, m = self.tc.compute_loss(self.TM.TranscoderTrainStepInput(sae_in=mlp_in.detach(), sae_out_true=mlp_out.detach(), step=step),
                                           l1_coefficient=self.l1, step=step)
            (loss / self.ga).backward()
        if (self.n + 1) % self.ga == 0:
            if self.clip is not None and self.clip > 0:
                torch.nn.utils.clip_grad_norm_(self.tc.parameters(), self.clip)
            self.opt.step()
            self.opt.zero_grad()
            self.updates += 1
        self.n += 1
        m["tokens"] = int(mlp_in.shape[0])
        return m

    def finish(self):
        for p in self.tc.parameters():
            p.requires_grad_(False)
        self.tc.eval()
        self.opt.zero_grad(set_to_none=True)


def cross_layer_contrib(first, last):
    """models.update_cross_layer_contrib_cache: W_dec(first) @ W_enc(last), detached, (n_features, n_features)."""
    return torch.matmul(first.W_dec, last.W_enc).detach().clone()


def save_transcoder(tc, path):
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in tc.state_dict().items()},
                "n_features": tc.cfg.n_features, "d_in": tc.cfg.d_in, "dtype": str(tc.cfg.dtype).replace("torch.", "")}, path)


def load_transcoder(TM, path, device):
    d = torch.load(path, map_location="cpu", weights_only=False)
    tc = new_transcoder(TM, d["d_in"], d["n_features"], getattr(torch, d["dtype"]), device)
    tc.load_state_dict(d["state_dict"])
    for p in tc.parameters():
        p.requires_grad_(False)
    return tc.eval()


# ------------------------------------------------------------------ the circuit loss
@dataclass
class CircuitParts:
    value: torch.Tensor | None      # the sequence's loss (already / n_answer), None when it could not be computed
    n_rows: int
    n_answer: int


class CircuitLoss:
    """The stage-2 circuit term for one sequence at a time (micro-batch 1).

    models._compute_attribution_loss -> AttributionLoss.forward -> _compute_attribution_loss_from_features with
    batch 1: teacher features under no_grad, student features with gradient, then the vendored per-sample
    `_compute_sample_attribution` on the answer rows; the sample's value is divided by its answer-token count.
    Upstream encodes every position and masks afterwards; the rows here are already the masked ones (and at most
    the first 512, where upstream truncates), which gives the same features and the same value
    (tests/test_dt013_mcd.py checks this against AttributionLoss.forward). The last-layer features upstream also
    computes are never read by `_compute_sample_attribution`, so they are not computed."""

    def __init__(self, L, teacher_first, student_first, C_t, C_s, top_k=None, temperature=None,
                 num_projections=None, num_swd_iterations=None, device="cpu"):
        self.fn = L.AttributionLoss(attribution_top_k=hp("top_k") if top_k is None else top_k,
                                    attribution_temperature=hp("temperature") if temperature is None else temperature,
                                    num_projections=hp("num_projections") if num_projections is None else num_projections,
                                    num_swd_iterations=hp("num_swd_iterations") if num_swd_iterations is None else num_swd_iterations,
                                    device=str(device))
        assert teacher_first.cfg.n_features == student_first.cfg.n_features, \
            "MCD reads the teacher's top-K flat indices in the student's matrix: both dictionaries need the same size"
        self.tf, self.sf, self.C_t, self.C_s = teacher_first, student_first, C_t, C_s
        self.max_answer = hp("max_answer_len")

    def set_student(self, student_first, C_s):
        self.sf, self.C_s = student_first, C_s

    def sequence(self, t_x0, s_x0, n_answer):
        """t_x0: (n, d_T) teacher layer-0 MLP inputs at the answer rows (stored); s_x0: (n, d_S) the student's, with
        gradient; n_answer: the sequence's answer-token count (the upstream denominator)."""
        n = int(t_x0.shape[0])
        assert n == int(s_x0.shape[0]) and n <= self.max_answer, (n, int(s_x0.shape[0]))
        if n == 0 or n_answer <= 0:
            return CircuitParts(None, n, n_answer)
        dev = s_x0.device
        with torch.no_grad():
            zt = self.tf.get_feature_activations(t_x0.to(dev, self.tf.cfg.dtype))
        zs = self.sf.get_feature_activations(s_x0.to(self.sf.cfg.dtype))
        v = self.fn._compute_sample_attribution(zt, None, zs, None, self.C_t.to(dev), self.C_s.to(dev))
        if v is None or not torch.isfinite(v).all():
            return CircuitParts(None, n, n_answer)
        return CircuitParts(v / n_answer, n, n_answer)


def combine(chosen: CircuitParts, rejected: CircuitParts | None):
    """models._forward_stage2, the 'standard methods' branch: the mean of the chosen and rejected values when both
    exist, else whichever exists."""
    vals = [p.value for p in (chosen, rejected) if p is not None and p.value is not None]
    if not vals:
        return None
    return vals[0] if len(vals) == 1 else (vals[0] + vals[1]) / 2.0


def check_only(only, items, what="--only"):
    """--only must name trainable notes. load_corpus drops a requested id silently (another split, an invalid trace,
    no targets, no mech targets for the mech arm); here that is an error, not a smaller run (the first GPU smoke,
    job 2206654, picked 8 ids by targets-file size and trained 5). The message carries counts only."""
    req = {x for x in only if x}
    miss = req - {it["example_id"] for it in items}
    if miss:
        raise ValueError(f"{what}: {len(miss)} of {len(req)} requested notes are not trainable here "
                         "(another split, an invalid trace, or no targets / mech targets)")


def warmup_factor(step, warmup):
    """trainer._calculate_warmup_factor: global_step / warmup while global_step <= warmup, then 1 (0 at step 0)."""
    if warmup <= 0:
        return 1.0
    return float(step) / float(warmup) if step <= warmup else 1.0


# ------------------------------------------------------------------ which positions
EVENT_KINDS = ("P1", "P2", "P2C")


def first_answer_rows(n_prompt, n_trace, cap=None):
    """Absolute positions of the first `cap` (512) answer tokens: upstream's mask is labels != -100 (the response
    tokens themselves) and _compute_sample_attribution keeps the first 512 of them."""
    cap = hp("max_answer_len") if cap is None else cap
    return torch.arange(n_prompt, n_prompt + min(n_trace, cap), dtype=torch.long)


def event_rows(events, n_prompt, n_trace, kinds=EVENT_KINDS, cap=None):
    """Absolute positions of the teacher's decision events (q of every P1 / P2 / P2C event; the precomputed mech
    targets' convention, absolute in the teacher's [prompt ; trace]); unique, ascending, inside the trace, the
    first `cap` kept (upstream's 512 truncation, which a note's event count stays far below)."""
    cap = hp("max_answer_len") if cap is None else cap
    q = sorted({int(e["q"]) for e in events if e.get("kind") in kinds and "q" in e and n_prompt <= int(e["q"]) < n_prompt + n_trace})
    return torch.tensor(q[:cap], dtype=torch.long)


def char_map_rows(t_rows_trace, t_trace_offsets, s_trace_starts):
    """Cross-tokenizer pairing (SmolLM3-3B): teacher trace token j -> the student trace token whose span contains
    the teacher token's first character (the rule the ULD path uses in the other direction). Inputs are
    trace-relative; returns student trace-relative indices."""
    c = t_trace_offsets[t_rows_trace, 0].long()
    i = torch.searchsorted(s_trace_starts.contiguous(), c, right=True) - 1
    return i.clamp(0, s_trace_starts.shape[0] - 1)


def lr_warmup_steps(warmup_frac, total_steps):
    """train_student.py's LR warmup: max(int(warmup * total_steps), 1)."""
    return max(int(warmup_frac * total_steps), 1)


def describe():
    return {"upstream": UPSTREAM, "hparams": {k: v[0] for k, v in MCD_HPARAMS.items()},
            "hparam_sources": {k: v[1] for k, v in MCD_HPARAMS.items()}, "shimmed_imports": list(_SHIMMED),
            "math": "per answer token t: top-K of z_T(t)[:,None]*C_T, same flat indices of z_S(t)[:,None]*C_S, "
                    "softmax(./T) both, SWD (1,K); mean over <=512 rows, / n_answer; x alpha x warmup"}
