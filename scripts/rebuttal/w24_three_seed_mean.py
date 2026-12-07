"""W2.4: three-seed MISTILL P2C ki@40 mean with a bootstrap-over-notes interval (per-note mean over the seeds,
10,000 resamples, seed 0) and its ratio to the base and to bf16 CoT-KD.
Input: the JSON written by `m4_paired.py --dump` with arms mech__s0..s2, base, vanilla_bf16__s0, e.g.
  python scripts/m4_paired.py --artifacts $A --prefix M6-SmolLM3-3B__ --pairs mech__s0:base,mech__s1:vanilla_bf16__s0,mech__s2:base \
    --kind P2C --k 40 --dump $A/REBUTTAL/W2.4/dump_p2c_k40.json
  python scripts/rebuttal/w24_three_seed_mean.py $A/REBUTTAL/W2.4/dump_p2c_k40.json
"""
import json, sys, random
d = json.load(open(sys.argv[1]))
arms = {k: v for k, v in d.items()} if isinstance(d, dict) else d
names = sorted(arms)
print("arms in dump:", names)
seeds = [n for n in names if "mech__s" in n]
base = [n for n in names if n.endswith("base")]
bf = [n for n in names if "vanilla_bf16" in n]
notes = sorted(set.intersection(*[set(arms[n]) for n in seeds]))
pn = [sum(arms[s][k] for s in seeds) / len(seeds) for k in notes]
m = sum(pn) / len(pn)
random.seed(0); bs = []
for _ in range(10000):
    smp = [pn[random.randrange(len(pn))] for _ in pn]; bs.append(sum(smp) / len(smp))
bs.sort()
print("three-seed MISTILL P2C ki@40: notes %d, mean %.3f [%.3f, %.3f]" % (len(notes), m, bs[250], bs[9750]))
for s in seeds:
    v = [arms[s][k] for k in notes]; print("  %s mean %.3f" % (s, sum(v) / len(v)))
for ref in base + bf:
    v = [arms[ref][k] for k in notes if k in arms[ref]]; print("  %s mean %.3f; three-seed / it = %.2fx" % (ref, sum(v) / len(v), m / (sum(v) / len(v))))
