#!/bin/bash
# DT-005 Stage A (programming): the network-dependence diagnostic -- the tasks whose canonical program failed with a network /
# DNS error in r1 or r2, re-run ONCE with DNS on (SANDBOX_DNS=1: /etc/resolv.conf, /etc/hosts bound read-only; still no /work,
# no /home) -> results_dns.jsonl. A pass there attributes the failure to the sandbox's missing network, not to the program.
set -uo pipefail
S=$HOME/dt005/bcb; RUN=${RUN:?}
python3 - "$RUN" <<'PY'
import json, re, sys
from pathlib import Path
run = Path(sys.argv[1]); NET = re.compile(r"name resolution|gaierror|URLError|ConnectionError|Max retries|NameResolution|urlopen error|getaddrinfo|Network is unreachable|dns\.google", re.I)
bad = set()
for f in run.glob("results_r*.s*.jsonl"):
    for l in f.read_text().splitlines():
        r = json.loads(l)
        if r["status"] != "pass" and NET.search(json.dumps(r)):
            bad.add(r["task_id"])
tasks = [json.loads(l) for l in (run / "tasks.jsonl").read_text().splitlines()]
(run / "tasks_dns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks if t["task_id"] in bad))
print("network-failing tasks:", len(bad), sorted(bad, key=lambda t: int(t.split("/")[1])))
PY
rm -f "$RUN/results_dns.jsonl"
SANDBOX_DNS=1 SANDBOX_WORK=/tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.dns bash "$S/sandbox.sh" "$RUN" python /sandbox/run_canonical.py --tasks /sandbox/tasks_dns.jsonl --out results_dns.jsonl --workers 4
rm -rf /tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.dns; echo DNS_DONE
