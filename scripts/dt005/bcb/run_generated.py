#!/usr/bin/env python3
"""Run INSIDE the BigCodeBench evaluation image (via sandbox.sh): each MODEL program -- the final ```python block a teacher / student
wrote, self-contained by the instruction, i.e. the `complete` split's solution as the official evaluation composes it -- against its
task's tests with the OFFICIAL checker bigcodebench.eval.untrusted_check and the same limits as run_canonical.py. Input
/sandbox/gen_tasks.jsonl ({key, task_id, solution, test, entry_point}); output /sandbox/<out>, one line per key (resumable).

  sandbox.sh <run dir> python /sandbox/run_generated.py --out results_gen.jsonl --workers 8
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "/sandbox")
from run_canonical import MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, err_class   # noqa: E402  (the same limits and error classes)


def one(t):
    from bigcodebench.eval import untrusted_check
    t0 = time.time()
    if not t["solution"].strip():
        return {"key": t["key"], "task_id": t["task_id"], "status": "no_code", "n_failed_tests": 0, "error_classes": [], "wall_s": 0.0}
    try:
        stat, details = untrusted_check(t["solution"], t["test"], t["entry_point"], MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, t.get("gt_time_limit", 60.0))
        infra = None
    except Exception as e:
        stat, details, infra = "infra_error", {}, f"{type(e).__name__}: {e}"
    errs = {k: err_class(v) for k, v in dict(details).items()}
    return {"key": t["key"], "task_id": t["task_id"], "status": stat, "n_failed_tests": len(errs), "error_classes": sorted({c for c, _ in errs.values()}),
            "errors": {k: v[1] for k, v in list(errs.items())[:6]}, "infra_error": infra, "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="/sandbox/gen_tasks.jsonl")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    out = os.path.join("/sandbox", a.out)
    done = {json.loads(l)["key"] for l in open(out) if l.strip()} if os.path.exists(out) else set()
    todo = [t for t in tasks if t["key"] not in done]
    print(f"{len(tasks)} programs, {len(done)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(one, t): t for t in todo}
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:
                t = futs[fu]; r = {"key": t["key"], "task_id": t["task_id"], "status": "infra_error", "infra_error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(r) + "\n"); f.flush()
    print("RUN_GENERATED_DONE", flush=True)


if __name__ == "__main__":
    main()
