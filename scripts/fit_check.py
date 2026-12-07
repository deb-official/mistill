import os, sys, glob, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

mp = sys.argv[1]
GiB = 1024**3
print("model:", mp)
tok = AutoTokenizer.from_pretrained(mp, local_files_only=True)

# a REAL workflow prompt, not a synthetic one
cands = sorted(glob.glob(os.path.join(os.environ.get("MISTILL_DURABLE", "."), "data/mimic4/*/**/prompt.txt"), recursive=True))
if cands:
    text = open(cands[0]).read()
    print(f"real prompt: {cands[0]}  ({len(text)} chars)")
else:
    text = "The patient was admitted with " * 500
    print("no prompt.txt found; using synthetic filler")

t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16,
                                         device_map="cuda:0", local_files_only=True)
print(f"weights loaded in {time.time()-t0:.1f}s")
print(f"params: {sum(p.numel() for p in m.parameters())/1e9:.2f}B")
w = torch.cuda.memory_allocated()/GiB
tot = torch.cuda.get_device_properties(0).total_memory/GiB
print(f"weights resident: {w:.1f} GiB of {tot:.1f} GiB  ({100*w/tot:.0f}%)")

enc = tok(text, return_tensors="pt").to("cuda:0")
n = enc.input_ids.shape[1]
print(f"prompt tokens: {n}")
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    out = m.generate(**enc, max_new_tokens=64, do_sample=False)
pk = torch.cuda.max_memory_allocated()/GiB
print(f"peak during 64-token generation: {pk:.1f} GiB  ({100*pk/tot:.0f}% of card)")
print(f"headroom left: {tot-pk:.1f} GiB")
print("continuation:", repr(tok.decode(out[0][n:], skip_special_tokens=True)[:120]))
print("FIT_CHECK_PASSED")
