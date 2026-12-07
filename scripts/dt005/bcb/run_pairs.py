#!/usr/bin/env python3
"""Run INSIDE the evaluation image (sandbox.sh): the four checks of every requirement-change pair in /sandbox/pairs.json with the official
checker and run_canonical.py's limits -- original solution x original tests, derived solution x derived tests, original solution x
derived tests (must fail), derived solution x original tests (informative). Output /sandbox/pair_results.jsonl."""
import json, sys, time
sys.path.insert(0, "/sandbox")
from run_canonical import MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, err_class   # noqa: E402


def check(code, test, entry):
    from bigcodebench.eval import untrusted_check
    stat, details = untrusted_check(code, test, entry, MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, 60.0)
    return stat, sorted({err_class(v)[0] for v in dict(details).values()})


def main():
    pairs = json.load(open("/sandbox/pairs.json"))
    with open("/sandbox/pair_results.jsonl", "w") as f:
        for p in pairs:
            t0 = time.time(); r = {"id": p["id"], "base": p["base"], "flip": p["flip"]}
            for name, code, test in (("orig_x_orig", p["original_solution"], p["original_test"]), ("der_x_der", p["derived_solution"], p["derived_test"]),
                                     ("orig_x_der", p["original_solution"], p["derived_test"]), ("der_x_orig", p["derived_solution"], p["original_test"])):
                stat, errs = check(code, test, p["entry_point"]); r[name] = stat; r[name + "_errors"] = errs
            r["accepted"] = r["orig_x_orig"] == "pass" and r["der_x_der"] == "pass" and r["orig_x_der"] != "pass"
            r["wall_s"] = round(time.time() - t0, 1)
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)
    print("RUN_PAIRS_DONE")


if __name__ == "__main__":
    main()
