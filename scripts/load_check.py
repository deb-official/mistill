import os, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
mp = sys.argv[1]
print("model path:", mp)
print("offline:", os.environ.get("HF_HUB_OFFLINE"), "| HF_HOME:", os.environ.get("HF_HOME"))
tok = AutoTokenizer.from_pretrained(mp, local_files_only=True)
print("tokenizer ok, vocab", len(tok))
t0 = time.time()
m = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
print(f"weights loaded in {time.time()-t0:.1f}s")
p = sum(x.numel() for x in m.parameters())
print(f"parameters: {p/1e9:.2f}B")
print("gpu mem allocated: %.1f GiB" % (torch.cuda.memory_allocated()/1024**3))
enc = tok("The patient was admitted with", return_tensors="pt").to("cuda:0")
with torch.no_grad():
    out = m.generate(**enc, max_new_tokens=12, do_sample=False)
print("generation:", repr(tok.decode(out[0], skip_special_tokens=True)))
print("LOAD_CHECK_PASSED")
