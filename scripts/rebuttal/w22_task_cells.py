"""W2.2: test task + M1 cells (micro/macro-F1, valid rate, P/R, LAS, M1 frac. positive) for the pool-0 RandHeads seeds,
the paper's RandHeads arms and MISTILL s0-s2.
Usage (AICR, under srun -p cpu): python scripts/rebuttal/w22_task_cells.py $MISTILL_DURABLE/artifacts/DT-001/eval
"""
import json, os, sys
E = sys.argv[1]
arms = ["Qwen3-4B__mech_randheads_pool0_t1__s1", "Qwen3-4B__mech_randheads_pool0_t1__s2",
        "Qwen3-4B__mech_randheads_t1__s0", "Qwen3-4B__mech_randheads_t1__s1",
        "Qwen3-4B__mech__s0", "Qwen3-4B__mech__s1", "Qwen3-4B__mech__s2"]
first = True
for a in arms:
    d = os.path.join(E, a)
    row = [a.ljust(40)]
    try:
        m = json.load(open(d + "/metrics.json"))
        if first:
            first = False
        row.append("F1 %.5f mac %.5f valid %.3f p %.4f r %.4f" % (m["micro_f1"], m["macro_f1"], m.get("answer_valid_rate", float("nan")), m["micro_p"], m["micro_r"]))
    except Exception as e:
        row.append("metrics -")
    try:
        l = json.load(open(d + "/las.json"))
        row.append("LAS %+.4f" % l.get("las", l.get("LAS", float("nan"))))
    except Exception:
        row.append("LAS -")
    try:
        mm = json.load(open(d + "/mechanism.json"))
        ph = mm
        row.append("M1 " + " ".join("%s %.3f" % (k, (ph.get(k) or {}).get("frac_positive", float("nan"))) for k in ["P1", "P2", "P2C"]))
    except Exception:
        row.append("M1 -")
    print(" | ".join(row))
