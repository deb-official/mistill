"""Hand-computed cases for mistill.metrics (DT-000 §0.3). Run: python tests/test_metrics.py"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.metrics import (head_tail_macro_f1, macro_f1, micro_f1, paired_bootstrap, precision_at_k,
                             propensities, psndcg_at_k, psp_at_k, ranking_report, wilcoxon_p)

preds = [["A", "B", "C"], ["A"], []]
golds = [["A", "B"], ["B"], ["C"]]
m = micro_f1(preds, golds)
# tp = 2, n_pred = 4, n_gold = 4 -> P = R = 0.5, F1 = 0.5
assert math.isclose(m["micro_p"], 0.5) and math.isclose(m["micro_r"], 0.5) and math.isclose(m["micro_f1"], 0.5)
assert [round(x, 3) for x in m["per_instance_f1"]] == [0.8, 0.0, 0.0]
mf = macro_f1(preds, golds)
# A: tp1 fp1 fn0 -> P .5 R 1 F .667; B: tp1 fp0 fn1 -> .667; C: tp0 fp1 fn1 -> 0
assert mf["n_labels"] == 3 and math.isclose(mf["macro_f1"], (2 / 3 + 2 / 3 + 0) / 3)
assert math.isclose(macro_f1(preds, golds, labels=["A"])["macro_f1"], 2 / 3)
# head/tail split by training counts
ht = head_tail_macro_f1(preds, golds, {"A": 100, "B": 3, "C": 1}, tail_max=3)
assert ht["n_tail"] == 2 and ht["n_head"] == 1 and math.isclose(ht["tail_macro_f1"], (2 / 3 + 0) / 2) and math.isclose(ht["head_macro_f1"], 2 / 3)

# ranking
assert precision_at_k(["A", "X", "B"], ["A", "B"], 2) == 0.5 and precision_at_k(["A"], ["A", "B"], 4) == 0.25
# propensities: rare labels get small p (large 1/p)
train = [["A", "B"]] * 90 + [["A", "C"]] * 10
prop = propensities(train, ["A", "B", "C", "Z"])
assert prop["A"] > prop["B"] > prop["C"] > prop["Z"]
# PSP@2: ranked [A, C] vs gold {A, C}: num = 1/pA + 1/pC, best = same -> 1.0; ranked [A, B] -> (1/pA)/(1/pA + 1/pC) < 0.5
assert math.isclose(psp_at_k(["A", "C"], ["A", "C"], 2, prop), 1.0)
v = psp_at_k(["A", "B"], ["A", "C"], 2, prop); assert 0 < v < 0.5, v
# nDCG: perfect ranking -> 1; swapped order with the rare one second is < 1
assert math.isclose(psndcg_at_k(["C", "A"], ["A", "C"], 2, prop), 1.0)
assert psndcg_at_k(["A", "C"], ["A", "C"], 2, prop) < 1.0
rep = ranking_report([["A", "C"], ["B"]], [["A", "C"], ["B", "C"]], prop, ks=(2,))
assert math.isclose(rep["P@2"], (1.0 + 0.5) / 2) and len(rep["per_instance_PSP@2"]) == 2

# paired statistics
a = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
b = [x + 0.1 for x in a]
pb = paired_bootstrap(a, b, n_boot=200)
assert math.isclose(pb["delta"], 0.1) and pb["ci_lo"] > 0.09 and pb["ci_hi"] < 0.11
assert wilcoxon_p(a, b) < 0.05 and math.isnan(wilcoxon_p(a[:3], b[:3]))
print("metrics OK")
