#!/usr/bin/env python3
"""Merge the sharded canonical-check rounds and write SUMMARY.md: status counts per round, flaky tasks (status differs between
r1 and r2), failure classes with an environment attribution (network / DNS, filesystem, NLTK data, other), the dev / held-out
split of the failures, wall time and CPUs from timing.jsonl, and (if present) the DNS-on diagnostic for the network failures.

  python -I canonical_summary.py <run dir> <out dir> <split.json>
"""
import json, re, sys
from collections import Counter
from pathlib import Path

run, out, split = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
out.mkdir(parents=True, exist_ok=True)
dev = set(split["dev_order"])
num = lambda t: int(t.split("/")[1])
NET = re.compile(r"name resolution|gaierror|URLError|ConnectionError|Max retries|NameResolution|urlopen error|getaddrinfo|Network is unreachable|dns\.google", re.I)


def env_class(r):
    txt = " ".join(r.get("error_classes", [])) + " " + " ".join(map(str, r.get("errors", {}).values())) + " " + str(r.get("infra_error") or "")
    if NET.search(txt):
        return "network"
    if "Read-only file system" in txt or "Permission denied" in txt:
        return "filesystem"
    if "Resource" in txt and "not found" in txt or "*****" in txt:
        return "nltk_data"
    return "other"


rounds = {}
for R in ("r1", "r2"):
    rows = {}
    for f in sorted(run.glob(f"results_{R}.s*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); rows[r["task_id"]] = r
    rounds[R] = rows
    with open(out / f"results_{R}.jsonl", "w") as g:
        for t in sorted(rows, key=num):
            g.write(json.dumps(rows[t]) + "\n")
ids = sorted(set(rounds["r1"]) | set(rounds["r2"]), key=num)
flaky = [t for t in ids if rounds["r1"].get(t, {}).get("status") != rounds["r2"].get(t, {}).get("status")]
fail_any = [t for t in ids if any(rounds[R].get(t, {}).get("status") != "pass" for R in rounds)]
timing = [json.loads(l) for l in (run / "timing.jsonl").read_text().splitlines() if l.strip()] if (run / "timing.jsonl").exists() else []
dns = {}
if (run / "results_dns.jsonl").exists():
    dns = {json.loads(l)["task_id"]: json.loads(l) for l in (run / "results_dns.jsonl").read_text().splitlines() if l.strip()}
L = ["# BigCodeBench v0.1.4 canonical programs in the official image (DT-005 Stage A)", "",
     "Image docker://bigcodebench/bigcodebench-evaluate v0.2.4 (amd64 digest sha256:1327bddf…), apptainer --containall, /work and /home",
     "invisible (probe.txt), no DNS, HOME=/tmp, NLTK data (stopwords, punkt, vader_lexicon, words, averaged_perceptron_tagger) at",
     "/sandbox/nltk_data. Checker: bigcodebench.eval.untrusted_check(complete_prompt + \"\\n\" + canonical_solution, test, entry_point,",
     "30 GiB AS, 30 GiB data, 10 MiB stack, min 1 s, gt_time_limit 60 s; per-task timeout = max(240, 60) + 1 s).", "",
     "| round | tasks | pass | fail | timeout | infra_error |", "|---|---|---|---|---|---|"]
for R, rows in rounds.items():
    c = Counter(r["status"] for r in rows.values())
    L.append(f"| {R} | {len(rows)} | {c.get('pass', 0)} | {c.get('fail', 0)} | {c.get('timeout', 0)} | {c.get('infra_error', 0)} |")
L += ["", f"Flaky (status differs r1 vs r2): {len(flaky)} — " + (", ".join(f"{t} ({rounds['r1'].get(t, {}).get('status')}→{rounds['r2'].get(t, {}).get('status')})" for t in flaky) or "none"),
      f"Not passing in at least one round: {len(fail_any)} (dev {sum(t in dev for t in fail_any)}, held-out {sum(t not in dev for t in fail_any)})", "",
      "| task | split | r1 | r2 | attribution | error classes (r1) | DNS-on diagnostic |", "|---|---|---|---|---|---|---|"]
attr = Counter()
for t in fail_any:
    r1, r2 = rounds["r1"].get(t, {}), rounds["r2"].get(t, {})
    a = env_class(r1 if r1.get("status") != "pass" else r2); attr[a] += 1
    d = dns.get(t, {}).get("status", "")
    L.append(f"| {t} | {'dev' if t in dev else 'held-out'} | {r1.get('status')} | {r2.get('status')} | {a} | {'; '.join(r1.get('error_classes', []))[:90]} | {d} |")
L += ["", "Attribution counts: " + ", ".join(f"{k} {v}" for k, v in attr.most_common()), ""]
if timing:
    for x in timing:
        L.append(f"- {x['round']} shard {x['shard']}: rc {x['rc']}, {x['wall_s']} s, {x['workers']} workers on {x['cpus']} CPUs ({x['host']}, job {x['job']})")
    tot = sum(x["wall_s"] for x in timing) / 2
    L.append(f"- per round: max shard wall {max(x['wall_s'] for x in timing if x['round'] == 'r1')} s (r1), {max(x['wall_s'] for x in timing if x['round'] == 'r2')} s (r2); ≈ {tot * 8 / 3600:.2f} CPU-h per round at 8 CPUs × 4 shards")
wall = sorted((r.get("wall_s", 0), t) for t, r in rounds["r1"].items())
L.append(f"- per-task wall (r1): median {wall[len(wall) // 2][0]} s, max {wall[-1][0]} s ({wall[-1][1]})")
(out / "SUMMARY.md").write_text("\n".join(L) + "\n")
(out / "summary.json").write_text(json.dumps({"rounds": {R: dict(Counter(r["status"] for r in rows.values())) for R, rows in rounds.items()},
                                              "flaky": flaky, "not_passing": fail_any, "attribution": dict(attr),
                                              "not_passing_dev": [t for t in fail_any if t in dev], "dns_diagnostic": {t: v.get("status") for t, v in dns.items()}}, indent=1))
print("\n".join(L))
