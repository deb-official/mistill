"""DistiLLM-2 vendored loss: zero when student == teacher (both terms), positive otherwise,
alpha adaptation clipped to [1e-2, base]. Run: python tests/test_distillm2.py"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.distillm2 import Distillm2State, _skew_forward_kl, _skew_reverse_kl

torch.manual_seed(0)
T, V = 6, 30
lt, ls = torch.randn(T, V) * 2, torch.randn(T, V) * 2
lab = lt.argmax(-1)
st = Distillm2State()
loss0, parts0 = st.loss(lt, lt, lab, lt, lt, lab)
assert loss0.abs() < 1e-5, loss0
loss1, parts1 = st.loss(ls, lt, lab, ls, lt, lab)
assert loss1 > 0 and parts1["chosen_skl"] > 0 and parts1["rejected_srkl"] > 0 and parts1["alpha_1"] == 0.1 and parts1["beta"] == 1.0
st.end_of_first_step()
assert st.logp_logq is not None
loss2, parts2 = st.loss(ls, lt, lab, ls, lt, lab)
assert 1e-2 <= parts2["alpha_1"] <= 0.1 + 1e-6 and 1e-2 <= parts2["alpha_2"] <= 0.1 + 1e-6
# gradient flows to the student logits only
ls_g = ls.clone().requires_grad_(True); lt_g = lt.clone().requires_grad_(True)
l, _ = Distillm2State().loss(ls_g, lt_g, lab, ls_g, lt_g, lab); l.backward()
assert ls_g.grad.abs().sum() > 0
# skew-forward KL at alpha -> 0 is the plain forward KL
fkl = (lt.log_softmax(-1).exp() * (lt.log_softmax(-1) - ls.log_softmax(-1))).sum(-1)
assert torch.allclose(_skew_forward_kl(lt.log_softmax(-1), ls.log_softmax(-1), 1e-6), fkl, atol=1e-3)
print("distillm2 OK")
