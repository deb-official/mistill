"""Diagnose the selective-attention vs output_attentions mismatch.

Distinguishes numerical noise from a structural bug: if my row were misaligned,
mis-scaled, or using the wrong mask, argmax/rank agreement and correlation would
break. If it is bf16 noise, the rows agree in structure and differ only in the
low-order bits, and the derived statistics (kurtosis) still track.
"""
import argparse, json, sys
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, "src")
from mistill.attn_capture import AttentionCapture

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager")
model.eval()
cfg = model.config
print("attn_impl as loaded:", cfg._attn_implementation)
print("sliding window:", getattr(cfg, "sliding_window", None),
      "| use_sliding_window:", getattr(cfg, "use_sliding_window", None),
      "| layer_types:", str(getattr(cfg, "layer_types", None))[:80])

enc = tok("The patient presents with progressive dyspnea and orthopnea. " * 12,
          return_tensors="pt").to(model.device)
S = enc.input_ids.shape[1]
layers = [0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1]

# SINGLE forward: capture and reference come from the same pass, same kernels.
# Two passes (even with identical inputs) drift in bf16 across 40 layers, which
# masquerades as a correctness bug.
cap = AttentionCapture(model, layers=layers)
with torch.no_grad(), cap.capturing():
    ref = model(**enc, output_attentions=True)
assert cap.q, "capture produced nothing -- the hook did not fire"

rows = []
for L in layers:
    for h in (0, cfg.num_attention_heads // 2, cfg.num_attention_heads - 1):
        for qp in (S // 4, S // 2, S - 1):
            mine = cap.attention_row(L, h, qp).double()
            theirs = ref.attentions[L][0, h, qp, : qp + 1].double()
            err = (mine - theirs).abs()
            corr = torch.corrcoef(torch.stack([mine, theirs]))[0, 1].item()
            k_mine = float(((mine - mine.mean()).pow(4).mean()) /
                           ((mine - mine.mean()).pow(2).mean() + 1e-6) ** 2 - 3)
            k_ref = float(((theirs - theirs.mean()).pow(4).mean()) /
                          ((theirs - theirs.mean()).pow(2).mean() + 1e-6) ** 2 - 3)
            rows.append(dict(layer=L, head=h, qpos=qp,
                             max_abs=float(err.max()), mean_abs=float(err.mean()),
                             corr=corr, argmax_same=bool(mine.argmax() == theirs.argmax()),
                             sum_mine=float(mine.sum()), sum_ref=float(theirs.sum()),
                             top1_mine=float(mine.max()), top1_ref=float(theirs.max()),
                             kurt_mine=k_mine, kurt_ref=k_ref))

worst = max(rows, key=lambda r: r["max_abs"])
print("\nWORST ROW:", json.dumps(worst, indent=2))
print(f"\nargmax agreement: {sum(r['argmax_same'] for r in rows)}/{len(rows)}")
print(f"min correlation:  {min(r['corr'] for r in rows):.6f}")
print(f"max |kurt diff|:  {max(abs(r['kurt_mine']-r['kurt_ref']) for r in rows):.4f}")
print(f"max mean_abs err: {max(r['mean_abs'] for r in rows):.2e}")

L, h, qp = worst["layer"], worst["head"], worst["qpos"]
m = cap.attention_row(L, h, qp).double(); t = ref.attentions[L][0, h, qp, : qp + 1].double()
tm = m.topk(5); print(f"\ntop-5 mine  idx={tm.indices.tolist()} val={[round(v,5) for v in tm.values.tolist()]}")
tt = t.topk(5); print(f"top-5 ref   idx={tt.indices.tolist()} val={[round(v,5) for v in tt.values.tolist()]}")

json.dump(dict(rows=rows, config=dict(
    sliding_window=getattr(cfg, "sliding_window", None),
    use_sliding_window=getattr(cfg, "use_sliding_window", None),
    attn_impl=cfg._attn_implementation)), open(args.out, "w"), indent=2)
print("\nwrote", args.out)
