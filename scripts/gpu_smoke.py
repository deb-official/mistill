import torch, time
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("compiled archs:", torch.cuda.get_arch_list())
n = torch.cuda.device_count()
print("device count:", n)
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1024**3:.1f} GiB")
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
print("device arch:", arch, "| supported by this build:", arch in torch.cuda.get_arch_list())

# real kernel execution -- this is what fails if the build lacks the arch
d = torch.device("cuda:0")
for dt in (torch.float32, torch.bfloat16):
    a = torch.randn(4096, 4096, device=d, dtype=dt)
    b = torch.randn(4096, 4096, device=d, dtype=dt)
    torch.cuda.synchronize(); t0 = time.time()
    c = a @ b
    torch.cuda.synchronize()
    print(f"matmul {dt}: ok, {2*4096**3/(time.time()-t0)/1e12:.1f} TFLOP/s, checksum {c.float().sum().item():.2f}")

import transformers
print("transformers", transformers.__version__)
from transformers import AutoConfig, AutoModelForCausalLM
cfg = AutoConfig.for_model("llama", hidden_size=256, num_hidden_layers=2,
                           num_attention_heads=4, intermediate_size=512, vocab_size=1000)
m = AutoModelForCausalLM.from_config(cfg).to(d).to(torch.bfloat16)
out = m(torch.randint(0, 1000, (2, 16), device=d))
print("transformer forward ok, logits", tuple(out.logits.shape))
print("SMOKE_TEST_PASSED")
