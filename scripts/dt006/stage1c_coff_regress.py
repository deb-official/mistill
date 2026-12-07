# canonical_offsets regression: locked (ed9c48f) vs amended. Prints ONLY counts / booleans / ratios -- never prompt, trace or note text.
import sys, re, json, glob, os, statistics
repo, D, old_f, new_f = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
models = sys.argv[5:]
sys.path.insert(0, os.path.join(repo, "scripts")); sys.path.insert(0, os.path.join(repo, "src"))
import train_student as TS                                   # the trainer's own encode_sequence (file unchanged by the fix)
from mistill.buckets import build_buckets, token_bucket
def fn(path):
    src = open(path).read()
    m = re.search(r"^def canonical_offsets\(.*?(?=^\S)", src, re.S | re.M)
    ns = {}; exec(m.group(0), ns); return ns["canonical_offsets"]
old, new = fn(old_f), fn(new_f)
from transformers import AutoTokenizer
exs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(D, "data/mimic4/dtk/dt_train_*/prompt.txt")))
exs = [e for e in exs if os.path.exists(os.path.join(D, "artifacts/TR-008/examples", e, "trace.txt"))][:120]
for mname in models:
    tok = AutoTokenizer.from_pretrained(os.path.join(D, "models", mname))
    r = dict(model=mname, n=0, old_raised=0, old_eq_new=0, old_ne_new=0, prompt_char_mismatch=0, trace_char_mismatch=0, loc_rstrip=0)
    cov, fr = [], []
    for ex in exs:
        prompt = open(os.path.join(D, "data/mimic4/dtk", ex, "prompt.txt")).read()
        trace = open(os.path.join(D, "artifacts/TR-008/examples", ex, "trace.txt")).read()
        ids, n_prompt, off, text = TS.encode_sequence(tok, prompt, trace, True)
        r["n"] += 1
        c_new = new(off, n_prompt, text, prompt)
        try:
            c_old = old(off, n_prompt, text, prompt)
            if c_old == c_new: r["old_eq_new"] += 1
            else: r["old_ne_new"] += 1
        except ValueError:
            r["old_raised"] += 1
        loc = prompt if prompt in text else prompt.rstrip(); r["loc_rstrip"] += (loc != prompt); pre = text.index(loc)
        full, tfull = prompt + trace, text + trace
        mapped = 0
        for i, ((a, b), (oa, ob)) in enumerate(zip(c_new, off)):
            if i < n_prompt:
                if b > a:
                    mapped += b - a
                    if prompt[a:b] != text[pre + a:pre + b]: r["prompt_char_mismatch"] += 1
            else:
                if full[a:b] != tfull[oa:ob]: r["trace_char_mismatch"] += 1
        cov.append(mapped / len(loc))
        tb = token_bucket(c_new[:n_prompt], build_buckets(prompt, trace))
        fr.append(sum(1 for x in tb if x != 0) / n_prompt)
    r["coverage_min"] = round(min(cov), 4); r["coverage_mean"] = round(statistics.mean(cov), 4)
    r["prompt_tokens_in_a_bucket_mean"] = round(statistics.mean(fr), 4)
    print(json.dumps(r), flush=True)
