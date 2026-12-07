#!/usr/bin/env python3
"""Host side, two subcommands (no task code runs on the host):
  prep  --runs <TR dir> <ST dir> ... --bcb $D/data/bigcodebench --run <sandbox run dir>
        -> <run>/gen_tasks.jsonl: one row per (run, example) with the parsed final code (the adapter's parse_answer), the task's tests
  merge --runs ... --run <sandbox run dir>
        -> writes each record.json's gold.passed / gold.status and score from <run>/results_gen.jsonl, and <TR>/EXEC.json (pass@1,
           status counts). A program without a result stays unscored (counted as a failure by the aggregate)."""
import argparse, json, sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from mistill.tasks import bigcodebench as bcb   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("prep", "merge")); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bcb", default=""); ap.add_argument("--run", required=True)
    a = ap.parse_args(); run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prep":
        import pandas as pd
        df = pd.read_parquet(Path(a.bcb) / "raw" / "v0.1.4.parquet").set_index("task_id")
        n = 0
        with open(run / "gen_tasks.jsonl", "w") as f:
            for R in a.runs:
                for d in sorted((Path(R) / "examples").iterdir()):
                    rec = json.loads((d / "record.json").read_text()); t = rec["gold"]["task_id"]
                    code = rec["pred"] if rec["answer_valid"] else ""
                    f.write(json.dumps({"key": f"{Path(R).name}/{d.name}", "task_id": t, "solution": code, "test": df.loc[t, "test"],
                                        "entry_point": df.loc[t, "entry_point"]}) + "\n"); n += 1
        print(f"prep: {n} programs -> {run / 'gen_tasks.jsonl'}")
        return
    res = {}
    for l in (run / "results_gen.jsonl").read_text().splitlines():
        if l.strip():
            j = json.loads(l); res[j["key"]] = j
    for R in a.runs:
        st, rows = Counter(), []
        for d in sorted((Path(R) / "examples").iterdir()):
            rec = json.loads((d / "record.json").read_text()); key = f"{Path(R).name}/{d.name}"
            r = res.get(key)
            if r:
                rec["gold"]["passed"] = r["status"] == "pass"; rec["gold"]["status"] = r["status"]
                rec["score"] = bcb.score_example(rec["pred"] if rec["answer_valid"] else "", rec["gold"]); rec["exec"] = r
                (d / "record.json").write_text(json.dumps(rec, indent=1))
            st[r["status"] if r else "unscored"] += 1
            rows.append({"passed": bool(r and r["status"] == "pass"), "answer_valid": rec["answer_valid"], "hit_cap": rec["hit_token_cap"], "n_gen_tokens": rec["n_gen_tokens"]})
        agg = bcb.aggregate(rows); agg.pop("per_instance", None)
        out = {"run": str(R), "status_counts": dict(st), **agg}
        (Path(R) / "EXEC.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))


if __name__ == "__main__":
    main()
