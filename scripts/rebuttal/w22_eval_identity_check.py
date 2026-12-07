"""W2.2: check that two evals with equal micro-F1 (pool-0 s2 vs MISTILL s1) loaded different checkpoints and made
different predictions (model path, P/R, per-note prediction identity, generation hashes).
Usage (AICR): python scripts/rebuttal/w22_eval_identity_check.py $MISTILL_DURABLE/artifacts/DT-001/eval
"""
import json, os, sys, hashlib
E = sys.argv[1]
A = ["Qwen3-4B__mech_randheads_pool0_t1__s2", "Qwen3-4B__mech__s1", "Qwen3-4B__mech_randheads_pool0_t1__s1"]
for a in A:
    m = json.load(open(os.path.join(E, a, "metrics.json")))
    print(a, "| model:", m.get("model"), "| n", m.get("n"), "| micro p/r", m.get("micro_p"), m.get("micro_r"), "| gen tok", m.get("mean_gen_tokens"))
def preds(a):
    out = {}
    for line in open(os.path.join(E, a, "predictions.jsonl")):
        r = json.loads(line)
        k = r.get("id") or r.get("note_id") or r.get("hadm_id") or str(len(out))
        out[k] = r
    return out
P = {a: preds(a) for a in A}
x, y = P[A[0]], P[A[1]]
keys = sorted(set(x) & set(y))
print("shared notes", len(keys), "| example keys", list(x[keys[0]].keys())[:12])
def sig(r):
    for f in ("pred_codes", "pred", "predicted", "codes", "answer"):
        if f in r: return json.dumps(r[f], sort_keys=True)
    return json.dumps({k: v for k, v in r.items() if k not in ("id",)}, sort_keys=True)[:400]
same = sum(sig(x[k]) == sig(y[k]) for k in keys)
print("pool0_s2 vs mech_s1: identical predictions on", same, "/", len(keys))
z = P[A[2]]; keys2 = sorted(set(x) & set(z))
print("pool0_s2 vs pool0_s1: identical predictions on", sum(sig(x[k]) == sig(z[k]) for k in keys2), "/", len(keys2))
for a in A:
    g = os.path.join(E, a, "generations")
    if os.path.isdir(g):
        fs = sorted(os.listdir(g))[:3]
        print(a, "generations:", len(os.listdir(g)), "files; first", fs)
        h = hashlib.md5(open(os.path.join(g, fs[0]), "rb").read()).hexdigest() if fs else None
        print("  md5 first gen", h)
