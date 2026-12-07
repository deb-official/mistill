#!/usr/bin/env python3
"""Run INSIDE the BigCodeBench evaluation image (via sandbox.sh): every task's canonical program -- complete_prompt + "\n" +
canonical_solution, the composition of the official ground-truth check -- against its tests with the OFFICIAL sample checker
bigcodebench.eval.untrusted_check and the official limits (address space / data 30 GiB, stack 10 MiB, min time 1 s; the
per-task timeout is the package's own). Writes one JSON line per task: status (pass / fail / timeout), the failing tests' error
classes (last traceback line), wall seconds. Input /sandbox/tasks.jsonl, output /sandbox/<out>.

  sandbox.sh <run dir> python /sandbox/run_canonical.py --out results_r1.jsonl --workers 24
"""
import argparse, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME = 30 * 1024, 30 * 1024, 10, 1


def err_class(trace):
    lines = [l for l in str(trace).strip().splitlines() if l.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Failure))\b", last)
    return (m.group(1) if m else last[:80]), last[:300]


def one(task):
    from bigcodebench.eval import untrusted_check
    t0 = time.time()
    code = task["complete_prompt"] + "\n" + task["canonical_solution"]
    try:
        stat, details = untrusted_check(code, task["test"], task["entry_point"], MAX_AS, MAX_DATA, MAX_STACK, MIN_TIME, task.get("gt_time_limit", 60.0))
        infra = None
    except Exception as e:          # the checker itself failed: an infrastructure error, not a test result
        stat, details, infra = "infra_error", {}, f"{type(e).__name__}: {e}"
    errs = {k: err_class(v) for k, v in dict(details).items()}
    return {"task_id": task["task_id"], "status": stat, "n_failed_tests": len(errs), "error_classes": sorted({c for c, _ in errs.values()}),
            "errors": {k: v[1] for k, v in list(errs.items())[:6]}, "infra_error": infra, "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="/sandbox/tasks.jsonl"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: every n-th task of the file, from the i-th")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)][: a.limit or None]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); tasks = tasks[i::n]
    done = set()
    out = os.path.join("/sandbox", a.out)
    if os.path.exists(out):
        done = {json.loads(l)["task_id"] for l in open(out) if l.strip()}
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"{len(tasks)} tasks, {len(done)} done, {len(todo)} to run, {a.workers} workers", flush=True)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(one, t): t["task_id"] for t in todo}
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:
                r = {"task_id": futs[fu], "status": "infra_error", "infra_error": f"{type(e).__name__}: {e}", "error_classes": [], "n_failed_tests": 0}
            f.write(json.dumps(r) + "\n"); f.flush(); n += 1
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"RUN_CANONICAL_DONE {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
