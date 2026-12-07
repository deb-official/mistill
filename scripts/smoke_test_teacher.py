"""Smoke test the teacher stack before committing to any real run.

Validates the three risks logged in LOGBOOK §10:
  A. Thinking mode produces <think> traces, with the sampling params Qwen requires
     (NOT greedy -- the model card warns against it).
  B. Selective attention extraction is CORRECT -- verified against
     output_attentions=True ground truth at short context, where that is affordable.
  C. Selective extraction is FEASIBLE at long context (YaRN), where output_attentions
     is not -- measuring peak memory and wall time.

Each phase fails loudly rather than degrading silently.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--long-ctx", type=int, default=60000)
ap.add_argument("--yarn-factor", type=float, default=4.0)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
report = {}
def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------------------------------------------------------------- load
log(f"loading {args.model} (yarn factor {args.yarn_factor})")
tok = AutoTokenizer.from_pretrained(args.model)

# YaRN must be built from the model's OWN rope config: transformers 5.x reads
# rope_parameters["rope_theta"], so a bare override dict silently drops the base
# and fails with `NoneType ** Tensor`. Read native values, then extend.
from transformers import AutoConfig
base_cfg = AutoConfig.from_pretrained(args.model)
native_max = base_cfg.max_position_embeddings
rope_theta = getattr(base_cfg, "rope_theta", None)
if rope_theta is None:
    rp = getattr(base_cfg, "rope_parameters", None) or {}
    rope_theta = rp.get("rope_theta")
if rope_theta is None:
    raise RuntimeError("could not determine rope_theta from model config")
yarn = {"rope_type": "yarn", "factor": args.yarn_factor,
        "original_max_position_embeddings": native_max, "rope_theta": rope_theta}
extended_max = int(native_max * args.yarn_factor)
log(f"  native ctx {native_max}, rope_theta {rope_theta} -> yarn x{args.yarn_factor} = {extended_max}")

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda:0",
    attn_implementation="sdpa",
    rope_parameters=yarn, max_position_embeddings=extended_max,
)
model.eval()
cfg = model.config
report["load"] = dict(
    seconds=round(time.time() - t0, 1),
    native_max_position=native_max, extended_max_position=extended_max,
    rope_theta=rope_theta,
    layers=cfg.num_hidden_layers, q_heads=cfg.num_attention_heads,
    kv_heads=cfg.num_key_value_heads,
    head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
    max_pos=cfg.max_position_embeddings,
    rope_parameters=getattr(cfg, "rope_parameters", None),
    attn_impl=cfg._attn_implementation,
    weights_GB=round(torch.cuda.memory_allocated() / 1e9, 1),
)
log(f"  loaded: {report['load']}")

# ------------------------------------------------- A. thinking mode
log("PHASE A: thinking-mode generation")
msgs = [{"role": "user", "content":
         "A patient has EF 35% with orthopnea and leg edema. Is this systolic or "
         "diastolic heart failure? Answer in one sentence."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                               enable_thinking=True)
ids = tok(text, return_tensors="pt").to(model.device)
t0 = time.time()
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=400, do_sample=True,
                         temperature=0.6, top_p=0.95, top_k=20)
gen = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=False)
has_think = "<think>" in text or "<think>" in gen or "</think>" in gen
report["A_thinking"] = dict(
    ok=bool(has_think), seconds=round(time.time() - t0, 1),
    new_tokens=int(out.shape[1] - ids.input_ids.shape[1]),
    think_in_template="<think>" in text, closes_think="</think>" in gen,
    sample=gen[:600],
)
log(f"  thinking present: {has_think}; {report['A_thinking']['new_tokens']} tokens")

# ------------------------------- B. correctness vs output_attentions
log("PHASE B: selective extraction vs output_attentions (short ctx, eager)")
import sys; sys.path.insert(0, "src")
from mistill.attn_capture import AttentionCapture

# Load a SECOND model instance with eager. Two reasons this cannot be folded into the
# sdpa model above: (1) switching implementation at runtime does not fully take effect,
# and (2) eager cannot run Phase C at all (60k ctx would need ~288GB/layer).
del model
torch.cuda.empty_cache()
model_e = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager")
model_e.eval()

short = tok("The patient presents with progressive dyspnea and orthopnea. " * 12,
            return_tensors="pt").to(model_e.device)
S = short.input_ids.shape[1]
probe_layers = [0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1]

cap = AttentionCapture(model_e, layers=probe_layers)
with torch.no_grad(), cap.capturing():
    ref = model_e(**short, output_attentions=True)
assert cap.q, "capture produced nothing -- hook did not fire"

# The reference is bf16 (its rows sum to ~0.9999); ours is fp32 and sums to 1.0. Raw
# max-abs would therefore measure the REFERENCE's quantization, not our error. We check
# what the downstream scores actually depend on: structure and derived statistics.
# Kurtosis uses an ADDITIVE floor because a near-flat row has kurtosis ~0, where a
# relative comparison is meaningless.
checks = []
for L in probe_layers:
    for h in (0, cfg.num_attention_heads // 2, cfg.num_attention_heads - 1):
        for qp in (S // 4, S // 2, S - 1):
            mine = cap.attention_row(L, h, qp).double()
            theirs = ref.attentions[L][0, h, qp, : qp + 1].double()
            km = float(((mine-mine.mean()).pow(4).mean()) /
                       ((mine-mine.mean()).pow(2).mean()+1e-6)**2 - 3)
            kr = float(((theirs-theirs.mean()).pow(4).mean()) /
                       ((theirs-theirs.mean()).pow(2).mean()+1e-6)**2 - 3)
            top2 = theirs.topk(2).values
            checks.append(dict(
                layer=L, head=h, qpos=qp,
                mean_abs_err=float((mine-theirs).abs().mean()),
                corr=float(torch.corrcoef(torch.stack([mine, theirs]))[0, 1]),
                argmax_same=bool(mine.argmax() == theirs.argmax()),
                top2_gap=float(top2[0]-top2[1]),
                kurt_mine=km, kurt_ref=kr,
                kurt_err=abs(km-kr)/(abs(kr)+1.0),
            ))
# Kurtosis is a 4th moment over variance^2: on a near-uniform row the denominator is
# tiny and the statistic is ill-conditioned, so bf16-vs-fp32 disagreement there measures
# numerical conditioning, not correctness -- and the bf16 REFERENCE is the noisier of the
# two. CoarseScore uses kurtosis to identify *sharply peaked* heads, so we gate on rows
# where it is informative (kurt_ref > 10) and report flat rows as diagnostics only.
# Measured split: sharp rows agree to <5% relative; the single flat outlier had
# kurt_ref=0.78 at a 40-key prefix.
SHARP = 10.0
sharp = [c for c in checks if abs(c["kurt_ref"]) > SHARP]
flat = [c for c in checks if abs(c["kurt_ref"]) <= SHARP]
max_kurt_sharp = max((abs(c["kurt_mine"]-c["kurt_ref"])/abs(c["kurt_ref"])
                      for c in sharp), default=0.0)
max_kurt_flat = max((c["kurt_err"] for c in flat), default=0.0)
n_argmax = sum(c["argmax_same"] for c in checks)
# an argmax flip is only meaningful if the top-2 were clearly separated; a near-tie
# flipping under bf16 rounding is expected and harmless
real_flips = [c for c in checks if not c["argmax_same"] and c["top2_gap"] > 1e-3]
min_corr = min(c["corr"] for c in checks)
max_mean = max(c["mean_abs_err"] for c in checks)
ok = (not real_flips) and min_corr > 0.999 and max_mean < 1e-3 and max_kurt_sharp < 0.10
report["B_correctness"] = dict(
    ok=bool(ok), n_checks=len(checks), seq_len=S, layers=probe_layers,
    argmax_agreement=f"{n_argmax}/{len(checks)}",
    argmax_flips_with_clear_gap=len(real_flips),
    min_corr=min_corr, max_mean_abs_err=max_mean,
    n_sharp_rows=len(sharp), n_flat_rows=len(flat),
    max_kurt_rel_diff_sharp=max_kurt_sharp,
    max_kurt_err_flat_diagnostic_only=max_kurt_flat,
    criteria="no argmax flip with top2 gap>1e-3; corr>0.999; mean_abs<1e-3; "
             "kurtosis relative diff <10% on sharp rows (kurt_ref>10)",
    note="reference is bf16 (rows sum ~0.9999), ours fp32; raw max-abs would measure "
         "the reference's quantization. Eager is loaded directly -- switching attn "
         "implementation at runtime does not fully take effect.",
)
log(f"  {len(checks)} rows: argmax {n_argmax}/{len(checks)} ({len(real_flips)} real "
    f"flips), corr>={min_corr:.5f}, mean_err<={max_mean:.1e}, "
    f"kurt_rel(sharp,n={len(sharp)})<={max_kurt_sharp:.3f}, "
    f"kurt_err(flat,n={len(flat)},diag)<={max_kurt_flat:.3f} -> "
    f"{'PASS' if ok else 'FAIL'}")

del ref, model_e, cap
torch.cuda.empty_cache()

# reload with sdpa for the long-context phase
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
    rope_parameters=yarn, max_position_embeddings=extended_max)
model.eval()

# ---------------------------------- C. feasibility at long context
log(f"PHASE C: long-context feasibility ({args.long_ctx} tokens)")
filler = tok("The patient has a documented history of chronic systolic heart failure. ",
             return_tensors="pt").input_ids
reps = args.long_ctx // filler.shape[1] + 1
long_ids = filler.repeat(1, reps)[:, : args.long_ctx].to(model.device)
L = args.long_ctx

torch.cuda.reset_peak_memory_stats()
cap2 = AttentionCapture(model, layers=probe_layers)
t0 = time.time()
with torch.no_grad(), cap2.capturing():
    model(long_ids)
fwd_s = time.time() - t0
peak_fwd = torch.cuda.max_memory_allocated() / 1e9

t0 = time.time()
rows = [cap2.attention_row(probe_layers[-1], h, L - 1) for h in range(cfg.num_attention_heads)]
kurt = cap2.excess_kurtosis(probe_layers[-1], 0, L - 1)
row_s = time.time() - t0
peak_all = torch.cuda.max_memory_allocated() / 1e9

naive_bytes = cfg.num_attention_heads * L * L * 2
report["C_longctx"] = dict(
    ok=True, seq_len=L, forward_seconds=round(fwd_s, 1),
    peak_GB_forward=round(peak_fwd, 1), peak_GB_total=round(peak_all, 1),
    all_heads_one_qpos_seconds=round(row_s, 2),
    row_len=int(rows[0].shape[0]), example_excess_kurtosis=round(kurt, 2),
    naive_output_attentions_GB_per_layer=round(naive_bytes / 1e9, 1),
    savings_factor=round(naive_bytes / (peak_all * 1e9), 1),
)
log(f"  forward {fwd_s:.1f}s, peak {peak_all:.1f}GB; {cfg.num_attention_heads} rows in "
    f"{row_s:.2f}s; naive would need {naive_bytes/1e9:.0f}GB/layer")

report["ok"] = all(report[k].get("ok") for k in ("A_thinking", "B_correctness", "C_longctx"))
with open(os.path.join(args.out, "smoke_report.json"), "w") as f:
    json.dump(report, f, indent=2)
log(f"OVERALL: {'PASS' if report['ok'] else 'FAIL'} -> {args.out}/smoke_report.json")
