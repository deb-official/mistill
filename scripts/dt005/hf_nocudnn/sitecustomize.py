"""Put on PYTHONPATH for the HF causal passes (attribute_heads.py, knockin_bins.py) of the DT-005 screen: disables PyTorch's
cuDNN SDPA backend at interpreter start. On Hopper (H100 / H200) cuDNN SDPA JITs one NVRTC kernel per new KV length, and these
passes forward single positions against caches of every length (playbook rule 45: 0.2 steps/s). The scripts themselves are
pinned by the DT-004 artifact lock, so the switch lives here instead of in them. No effect on the RTX Pro 6000 (sm_120)."""
import os

os.environ.setdefault("TORCH_CUDNN_SDPA_ENABLED", "0")
try:
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
except Exception:          # no torch in this interpreter (e.g. a tool env): nothing to switch
    pass
