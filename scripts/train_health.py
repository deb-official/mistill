"""Loss-trajectory health check for a train_student.py log (DT-001 tier 1 onward).

    cat <run.log> | python scripts/train_health.py          -> one line: OK | ... or WARN <reasons> | ...

Why this exists: in DT-000 the GOLD arm's loss silently moved the wrong way during on-policy training
and the run finished at micro-F1 0.000 before anyone read the log. Every long batch since runs this
over each lane's log every ~30 min (playbook rule 31). Flags:
  * NaN in any logged quantity at the latest step
  * CE rising monotonically over the last K logged steps
  * a phase total (P1 / P2) rising monotonically over the last K
  * the generation probe reporting bare_category > 0 or answer_list == 0 -- GOLD's collapse signature
The summary after '|' gives first->last CE, loss and phase totals and the latest probe, so a human can
read the trend at a glance. Stalls (no new step line) are the caller's job: this script sees only text.
"""

import sys, re
K = 4
steps = []; probes = []
for line in sys.stdin:
    m = re.search(r"ep (\d+) step (\d+)/(\d+) loss ([\d.na]+) ce ([\d.na]+) kl ([\d.na]+)(?: P1 ([\d.na]+).*?P2 ([\d.na]+))?", line)
    if m: steps.append((int(m.group(2)), int(m.group(3))) + tuple(float(x) if x not in ("nan",) else float("nan") for x in m.groups()[3:] if x is not None))
    p = re.search(r"probe .*bare_category ([\d.]+) .*answer_list ([\d.]+)", line)
    if p: probes.append((float(p.group(1)), float(p.group(2))))
if not steps: print("NOSTEPS"); sys.exit(0)
warn = []
last = steps[-1]
if any(x != x for x in last[2:]): warn.append("NaN")
def rising(idx, rel=0.05):
    """monotone up over the last K logged steps AND up by more than rel overall -- a plateau's batch-to-batch
    wobble (SmolLM3's P2 total, 1.74-1.84 for 60 steps) is not a trend"""
    xs = [s[idx] for s in steps[-K:] if len(s) > idx]
    return len(xs) >= K and all(b > a for a, b in zip(xs, xs[1:])) and xs[-1] > xs[0] * (1 + rel)
if rising(3): warn.append(f"CE rising {steps[-K][3]:.3f}->{last[3]:.3f}")
if len(last) > 6 and rising(5, 0.10): warn.append(f"P1 rising ->{last[5]:.3f}")   # phase totals swing with batch composition (rows 450-730): 10%
if len(last) > 6 and rising(6, 0.10): warn.append(f"P2 rising ->{last[6]:.3f}")
if probes and probes[-1][0] > 0: warn.append(f"probe bare_category {probes[-1][0]}")
if probes and probes[-1][1] == 0: warn.append("probe answer_list 0")
first = steps[0]
summ = f"step {last[0]}/{last[1]} ce {first[3]:.3f}->{last[3]:.3f} loss {first[2]:.3f}->{last[2]:.3f}" + (f" P1 {first[5]:.2f}->{last[5]:.2f} P2 {first[6]:.2f}->{last[6]:.2f}" if len(last) > 6 else "") + (f" probe bare {probes[-1][0]} ans {probes[-1][1]}" if probes else "")
print(("WARN " + "; ".join(warn) if warn else "OK") + " | " + summ)
