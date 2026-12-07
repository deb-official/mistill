"""The GOLD memory override (scripts/train_opd.py::make_lean_gold): logits are computed only from
the completion's predictor position onward and every tensor the ULD loss receives is sliced to
the same window, so the loss sees exactly the rows upstream would have selected from full
logits. Run: python tests/test_lean_gold.py (needs torch; no TRL, the base class is faked)."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_opd import make_lean_gold

IGN = -100


class FakeBase:                                    # stands in for GOLDTrainer
    def compute_loss(self, *a, **k):
        raise AssertionError("upstream path must not be taken on the ULD branch")


class FakeLossFn:
    ignore_index = IGN
    last_matched_loss = None; last_unmatched_loss = None

    def _get_start_and_size_answers(self, labels):     # upstream's rule
        idx, size = [], []
        for row in labels:
            m = row.ne(IGN)
            idx.append(int(m.nonzero()[0]) if m.any() else 0); size.append(int(m.sum()))
        return idx, size

    def __call__(self, **kw):
        self.got = kw
        return kw["student_logits"].float().sum() * 0 + 1.0


def fake_model(V):
    """logits whose value encodes the absolute position: row p of the kept window is p."""
    def f(input_ids, attention_mask, logits_to_keep, **kw):
        B, L = input_ids.shape
        pos = torch.arange(L - logits_to_keep, L).float()
        return SimpleNamespace(logits=pos.view(1, -1, 1).expand(B, -1, V).clone())
    return f


def build_teacher(tok, prompts, completions):
    # teacher: prompt 7 tokens, completion 4 tokens (right-padded batch)
    B = len(prompts); L = 7 + 4
    ids = torch.arange(L).repeat(B, 1); labels = ids.clone(); labels[:, :7] = IGN
    labels[1, 10] = IGN                                     # second item's completion is 3 tokens
    mask = torch.ones(B, L, dtype=torch.long)
    boff = torch.stack([torch.arange(L), torch.arange(L) + 1], -1).repeat(B, 1, 1)
    return ids, labels, mask, boff


Lean = make_lean_gold(FakeBase, build_teacher, torch)
tr = Lean.__new__(Lean)
tr.use_uld_loss = True; tr.teacher_tokenizer = object(); tr._teacher_processor = None
tr.accelerator = SimpleNamespace(device="cpu"); tr.uld_loss_fn = FakeLossFn()
tr.teacher_model = type("T", (), {"eval": lambda self: None, "__call__": lambda self, **kw: fake_model(5)(**kw)})()
tr._get_model_forward_kwargs = lambda inputs: {}
tr.args = SimpleNamespace(gradient_accumulation_steps=2)
tr._matched_sum = tr._unmatched_sum = tr._matched_step_eq = tr._unmatched_step_eq = 0.0

# student batch: prompt 20 tokens, completions of 6 and 4 tokens, right padded to 26
B, L = 2, 26
ids = torch.arange(L).repeat(B, 1); labels = ids.clone(); labels[:, :20] = IGN; labels[1, 24:] = IGN
inputs = {"input_ids": ids, "attention_mask": torch.ones(B, L, dtype=torch.long), "labels": labels,
          "byte_offsets": torch.stack([torch.arange(L), torch.arange(L) + 1], -1).repeat(B, 1, 1),
          "original_prompt_text": ["p", "p"], "original_completion_text": ["c", "c"]}
loss = tr.compute_loss(fake_model(9), inputs)
g = tr.uld_loss_fn.got
# student window: from the predictor position (19) to the end -> 7 rows; first answer row at index 1
assert g["student_logits"].shape == (B, 7, 9) and g["student_logits"][0, 0, 0] == 19 and g["student_logits"][0, 1, 0] == 20
assert g["student_labels"].shape == (B, 7) and tr.uld_loss_fn._get_start_and_size_answers(g["student_labels"]) == ([1, 1], [6, 4])
assert torch.equal(g["student_input_ids"], ids[:, 19:]) and torch.equal(g["student_byte_offsets"], inputs["byte_offsets"][:, 19:])
# teacher window: predictor position 6 -> 5 rows; answer starts at index 1 with sizes 4 and 3
assert g["teacher_logits"].shape == (B, 5, 5) and g["teacher_logits"][0, 0, 0] == 6
assert tr.uld_loss_fn._get_start_and_size_answers(g["teacher_labels"]) == ([1, 1], [4, 3])
assert g["teacher_byte_offsets"].shape == (B, 5, 2) and g["teacher_input_ids"].shape == (B, 5)
# upstream's bayesian slice on the window (start-1 .. start-1+size) picks rows 0..size-1 == absolute rows start-1..
s_rows = g["student_logits"][0, 0:6, 0].tolist(); assert s_rows == [19, 20, 21, 22, 23, 24]
assert float(loss) == 1.0 and tr._matched_step_eq == 0.5
# non-ULD configurations fall through to upstream
tr2 = Lean.__new__(Lean); tr2.use_uld_loss = False; tr2.teacher_tokenizer = None
try:
    tr2.compute_loss(None, {}); raise SystemExit("should have delegated")
except AssertionError as e:
    assert "upstream" in str(e)
print("lean GOLD OK")
