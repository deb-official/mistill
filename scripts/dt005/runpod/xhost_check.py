"""Cross-host check for the DT-005 pilot's pod runs (fixed 2026-10-28 16:42, before MISTILL s1's step 10 was logged on the pod).

MISTILL s1 on the Runpod H200 (from step 0) against its first Explorer H200 attempt (same seed, same data order, from step 0; cancelled
at step 160): at the logged steps within gate 3's 12-step horizon (5 and 10), each of loss / ce / kl / P2 must lie within 2 x gate 3's
U2 - U run-to-run floor on this device type (reliability/NVIDIA_H200/RESUME_CHECK_mech.md: loss 0.000638, ce 0.000343, kl 0.00041,
P2 0.00205) -- the criterion gate 3 applied to a resumed run, here applied across hosts. Steps 15 / 20 are printed for information only.
  python xhost_check.py <pod metrics.jsonl> <explorer metrics.jsonl>
"""
import json
import sys

FLOOR = {"loss": 0.000638, "ce": 0.000343, "kl": 0.00041, "P2": 0.00205}


def by_step(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if "step" in r and "loss" in r:
            out.setdefault(r["step"], r)  # first occurrence
    return out


pod, ex = by_step(sys.argv[1]), by_step(sys.argv[2])
ok = True
for step in (5, 10, 15, 20):
    if step not in pod or step not in ex:
        print(f"step {step}: not logged on both ({step in pod} / {step in ex})")
        if step <= 10:
            ok = False
        continue
    cells = []
    for k, f in FLOOR.items():
        d = abs(pod[step][k] - ex[step][k])
        within = d <= 2 * f
        if step <= 10 and not within:
            ok = False
        cells.append(f"{k} |d| {d:.6f} (2x floor {2 * f:.6f}) {'ok' if within else 'OVER'}")
    print(f"step {step}{'' if step <= 10 else ' (information)'}: " + "; ".join(cells))
print("CROSS_HOST_CHECK", "PASS" if ok else "FAIL")
