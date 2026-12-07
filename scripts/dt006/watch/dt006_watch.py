#!/usr/bin/env python3
"""DT-006 job watcher for AICR (the author's go 2026-10-31: "design a watcher that helps you keep track and intervene if needed ... make
sure every job runs properly"). DETECTION ONLY: it never cancels, resubmits or reads results; it writes events the session acts on.

Runs inside dt006_watch.sbatch on the cpu partition and polls every `poll_s` (config.json beside the state, re-read every poll, so the
session can extend it live). Per watched job (name_allow / name_deny regexes, job id >= min_jobid; the 8B session's jobs are never watched):
  * state from sacct (authoritative; squeue only adds pending reasons and live elapsed) -- a job is terminal only when sacct says so,
    and a failing squeue / sacct is counted, never read as "every job gone" (playbook rule 69);
  * a non-COMPLETED terminal state -> ALERT with the failure signature from its log tails (OOM, Traceback, CaptureDone, time limit ...);
  * a COMPLETED job -> its family's OUTPUT check (outputs, not markers: rule 37) -> DONE, or ALERT when outputs are missing;
  * pending on a reason that never clears by itself (DependencyNeverSatisfied, held, ...) -> ALERT; RUNNING with silent logs for
    `stall_min` -> WARN;
  * training cells (`cells`): metrics.jsonl -> a non-finite loss, or CE / P2 rising (last-5 mean > 1.25 x first-5, the pilot_health rule
    scaled to 124 steps) -> ALERT (the stop rule); peak memory above `mem_warn_frac` of the device -> WARN (the in-process leak);
  * pre-registered reads (`reads`): every input present -> READY, once;
  * STATUS on start and every `status_every_s`.
Files in --dir: events.log ("<iso> <LEVEL> <text>", append-only), state.json, status.txt (the full table, rewritten every poll),
heartbeat, ack (job ids, master ids, job names or event keys, one per line, written by the session: no ALERT for them), STOP, EXITED.
Levels: ALERT / WARN / READY / STATUS wake the session (the laptop relay); DONE / START / INFO are the record.
Local test: DT006_WATCH_FAKE=<dir with squeue.txt, sacct.txt> python3 dt006_watch.py --dir <w> --once
"""
import argparse, json, math, os, re, subprocess, time
from collections import Counter
from pathlib import Path

USER = os.environ.get("USER", "")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
LIVE = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "SUSPENDED", "RESIZING"}
BAD_PENDING = ("DependencyNeverSatisfied", "JobHeldAdmin", "JobHeldUser", "launch failed", "BadConstraints", "PartitionTimeLimit",
               "MaxWallDurationPerJobLimit", "InvalidAccount", "InvalidQOS", "PartitionDown", "NodeDown")
SIG = re.compile(r"OutOfMemoryError|out of memory|CaptureDone|Traceback|Error\b|Exception\b|Killed|oom[-_]kill|DUE TO TIME LIMIT|"
                 r"CANCELLED AT|Segmentation fault|Bus error|No space left|Disk quota|NCCL|CUDA error|cudaError")
EXC = re.compile(r"^(\w+\.)*\w*(Error|Exception|CaptureDone)\b")
OUTBAD = re.compile(r"rc=[1-9]|\brc [1-9]|no model at|missing /|INCOMPLETE|MISMATCH|REFUSED|-- skipped|not matching|GUARD:|guard failed|"
                    r"failed rc=|not finished after")
HDR = re.compile(r"(?:codiesp transfer|xtask (?P<task>\S+)) steps=(?P<steps>.+?) arms=(?P<arms>.+?) on \S+ ")
PACK = re.compile(r"\] (?P<arm>\S+) pack (?:(?P<tag>\S+) )?rc=(?P<rc>\d+) gens=(?P<g>\d+) records=(?P<r>\d+)")
MECH = re.compile(r"\] (?P<arm>\S+) mech: attr=(?P<x>\d+)/(?P<n>\d+) causal=(?P<c>\w+)")
MCONF = re.compile(r"\] (?P<arm>\S+) mechconf(?: (?P<tag>[^:\s]+))?: causal(?:_conf)?=(?P<c>\w+)")
XT = re.compile(r"\] (?P<arm>\S+) (?P<task>musique|bigcodebench): attr=(?P<x>\d+)/(?P<n>\d+) sets=(?P<sets>\w+) pass2=(?P<p>\d+) causal=(?P<c>\w+)")


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sh(name, cmd, timeout=90):
    fake = os.environ.get("DT006_WATCH_FAKE")
    if fake:
        p = Path(fake) / f"{name}.txt"
        return p.read_text() if p.exists() else None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def tail(p, nbytes=131072):
    """The last nbytes of a log as stripped non-empty lines (progress bars split on carriage returns)."""
    if not p:
        return []
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - nbytes)); s = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [l.strip() for l in re.split(r"[\r\n]+", s) if l.strip()]


def count_records(d):
    try:
        return sum(1 for e in os.scandir(d) if e.is_dir() and os.path.exists(os.path.join(e.path, "record.json")))
    except OSError:
        return 0


def nlines(p):
    try:
        with open(p) as f:
            return sum(1 for l in f if l.strip())
    except OSError:
        return -1


def master(jid):
    return jid.split("_")[0]


def short(name):
    s = name.replace("Qwen3-4B__", "").replace("SmolLM3-3B__", "smol:").replace("randheads_pool0_", "rh_").replace("randheads_", "rh_")
    return s.replace("_l0.1__", "_").replace("_l0.3__", "_").replace("__", "_")


# ------------------------------------------------------------------ slurm
def parse_sacct(txt):
    jobs = {}
    for line in txt.splitlines():
        f = line.split("|")
        if len(f) < 10 or not f[0]:
            continue
        jid, name, state, elapsed, exitc, part, node, so, se, wd = f[:10]
        jobs[jid] = {"id": jid, "name": name, "state": state.split()[0] if state else "", "state_raw": state, "elapsed": elapsed,
                     "exit": exitc, "partition": part, "node": node, "stdout": so, "stderr": se, "workdir": wd, "reason": ""}
    return jobs


def parse_squeue(txt):
    q = {}
    for line in txt.splitlines():
        f = line.split("|")
        if len(f) < 7 or not f[0]:
            continue
        jid, name, state, elapsed, reason, part, node = f[:7]
        q[jid] = {"id": jid, "name": name, "state": state, "elapsed": elapsed, "reason": reason.strip("()"), "partition": part, "node": node}
    return q


def watched(cfg, j):
    m = re.match(r"\d+", j["id"])
    return bool(m and int(m.group()) >= cfg["min_jobid"] and re.search(cfg["name_allow"], j["name"])
                and not re.search(cfg["name_deny"], j["name"]))


def log_paths(cfg, j):
    name, jid = j["name"], j["id"]; m = master(jid); idx = jid.split("_")[1] if "_" in jid and "[" not in jid else ""
    exp = lambda p: p.replace("%x", name).replace("%A", m).replace("%a", idx).replace("%j", jid if not idx else m).replace("%u", USER)
    L = Path(cfg["logs"]); wd = j.get("workdir") or ""
    outs = [exp(j.get("stdout") or ""), str(L / f"{name}.{m}.out"), str(L / f"{name}.{m}_{idx}.out") if idx else "",
            f"{wd}/slurm-{m}.out" if wd else "", f"{wd}/slurm-{m}_{idx}.out" if wd and idx else ""]
    errs = [exp(j.get("stderr") or ""), str(L / f"{name}.{m}.err"), str(L / f"{name}.{m}_{idx}.err") if idx else "",
            f"{wd}/slurm-{m}.out" if wd else ""]
    pick = lambda c: next((p for p in c if p and os.path.isfile(p)), "")
    return pick(outs), pick(errs)


def signature(out, err):
    el = [l for l in tail(err) if "it/s]" not in l and "s/it]" not in l and not l.startswith("Loading weights")]
    exc = [l for l in el if EXC.match(l)]
    hits = [l for l in el if SIG.search(l)]
    stepd = [l for l in el if "slurmstepd" in l]
    s = stepd[-1] if stepd else (exc[-1] if exc else (hits[-1] if hits else ""))
    ob = [l for l in tail(out) if OUTBAD.search(l)]
    o = ob[-1] if ob else ""
    return " | ".join(x[:230] for x in (s, o) if x) or "(no failure signature in the log tails)"


# ------------------------------------------------------------------ output checks per job family
def family(cfg, name):
    for f in cfg["families"]:
        m = re.search(f["re"], name)
        if m:
            return f, m
    return {"kind": "plain"}, None


def verify_transfer(cfg, out):
    L = tail(out, 16 << 20); hdr = next((HDR.search(l) for l in L if HDR.search(l)), None)
    if not hdr:
        return False, "no launcher header in the log"
    steps, arms = hdr.group("steps").split(), hdr.group("arms").split()
    S = Path(cfg["durable"]) / "data/codiesp/screen"; probs = []
    for arm in arms:
        al = [l for l in L if f"] {arm} " in l]
        if any("no model at" in l or "-- skipped" in l for l in al):
            probs.append(f"{arm}: skipped / no model"); continue
        if "gen" in steps:
            packs = [m for m in (PACK.search(l) for l in al) if m]
            if not packs:
                probs.append(f"{arm} gen: no pack line")
            for p in packs:
                tag = p.group("tag") or "conf"; need = nlines(S / tag / "manifest.jsonl")
                if int(p.group("rc")) or int(p.group("r")) != need:
                    probs.append(f"{arm} gen {tag}: records {p.group('r')}/{need} rc={p.group('rc')}")
        if "mech" in steps:
            mm = [m for m in (MECH.search(l) for l in al) if m]
            if not mm or mm[-1].group("c") != "yes" or mm[-1].group("x") != mm[-1].group("n"):
                probs.append(f"{arm} mech: {mm[-1].group(0)[2:] if mm else 'no summary line'}")
        if "mechconf" in steps:
            mc = [m for m in (MCONF.search(l) for l in al) if m]
            if not mc or any(x.group("c") != "yes" for x in mc):
                probs.append(f"{arm} mechconf: {[x.group(0)[2:] for x in mc] or 'no summary line'}")
    return (not probs), (f"{len(arms)} arms ok ({' '.join(steps)})" if not probs else "; ".join(probs)[:500])


def verify_xtask(cfg, out):
    L = tail(out, 16 << 20); hdr = next((HDR.search(l) for l in L if HDR.search(l)), None)
    if not hdr or not hdr.group("task"):
        return False, "no xtask header in the log"
    task, arms = hdr.group("task"), hdr.group("arms").split()
    X = Path(cfg["durable"]) / "artifacts" / cfg["xtask_root"] / task; probs = []
    # inputs whose teacher trace carries no event are skipped by attribution ("no events, skipping"): the expected count is the
    # reference runs' own on the same traces (config xtask_expect_attr; MuSiQue mq_rank 90 / 102 in DT-004's HD-S, programming b02
    # 97 / 100 in DT-005's), else the manifest
    exp = cfg.get("xtask_expect_attr", {}).get(task)
    for arm in arms:
        xs = [m for m in (XT.search(l) for l in L if f"] {arm} " in l) if m]
        files = all((X / arm / f"CAUSAL-assess_{k}.json").exists() for k in ("P2", "P2C"))
        x_ok = bool(xs) and (int(xs[-1].group("x")) >= int(exp) if exp is not None else xs[-1].group("x") == xs[-1].group("n"))
        if not xs or xs[-1].group("sets") != "yes" or xs[-1].group("c") != "yes" or not x_ok or not files:
            probs.append(f"{arm}: {xs[-1].group(0)[2:] if xs else 'no summary line'}; causal files {'y' if files else 'n'}")
    return (not probs), (f"{task}: {len(arms)} arms ok" if not probs else "; ".join(probs)[:500])


def verify(cfg, j, out, jobs):
    D = Path(cfg["durable"]); A = D / "artifacts"; fam, m = family(cfg, j["name"]); k = fam["kind"]
    if k == "train":
        run = m.group("run")
        if (A / cfg["cells"]["root"] / run / "final" / "config.json").exists():
            return True, "final/ present"
        live = [x for x in jobs.values() if master(x["id"]) == master(j["id"]) and x["id"] != j["id"] and x["state"] in LIVE]
        if live:
            return True, f"segment ended without final/ — next element {live[0]['id']} {live[0]['state']}"
        return False, "the run ended without final/config.json"
    if k == "eval":
        E = A / cfg["eval_root"] / m.group("run")
        sets = (E / "HD-rank-b0" / "head_sets_contrast_trace.json").exists(); cz = (E / "CAUSAL-b1_P2C.json").exists()
        rec = count_records(E / "GEN-conf" / "examples")
        return (sets and cz and rec == 100), f"own-heads sets {'y' if sets else 'n'}, CAUSAL-b1 {'y' if cz else 'n'}, conf records {rec}/100"
    if k == "transfer":
        return verify_transfer(cfg, out)
    if k == "xtask":
        return verify_xtask(cfg, out)
    if k == "traces":
        rec = count_records(A / fam["dir"] / "examples"); ev = (A / fam["events"]).exists()
        return (rec == fam["n"] and ev), f"records {rec}/{fam['n']}, events {'y' if ev else 'n'}"
    if k == "manifest":
        n = nlines(D / fam["path"])
        return n == fam["n"], f"manifest {n}/{fam['n']}"
    if k == "pull":
        L = tail(out, 4 << 20); v = sum("VERIFIED" in l for l in L); bad = [l for l in L if "MISMATCH" in l]
        return (not bad and v > 0), f"{v} verified" + (f"; {bad[-1][:150]}" if bad else "")
    if k == "mirror":
        L = tail(out, 4 << 20); pend = [l for l in L if "pending:" in l]; nc = [l for l in pend if not l.rstrip().endswith("pending: 0")]
        bad = any("MISMATCH" in l for l in L)
        return (bool(pend) and not nc and not bad), f"{len(pend)} trees, {len(nc)} not converged" + ("; MISMATCH" if bad else "")
    bad = [l for l in tail(out) if OUTBAD.search(l)]
    return (not bad), (bad[-1][:220] if bad else "exit 0, no failure line in the log")


# ------------------------------------------------------------------ cells, reads, status
def health(cfg, jobs, emit):
    C = cfg["cells"]; R = Path(cfg["durable"]) / "artifacts" / C["root"]; prog = {}
    for run in C["runs"]:
        fin = (R / run / "final" / "config.json").exists(); recs = []
        try:
            with open(R / run / "metrics.jsonl") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("kind") != "probe" and "step" in r:
                        recs.append(r)
        except OSError:
            pass
        if not recs:
            prog[run] = "final" if fin else "not started"; continue
        by = {}
        for r in recs:
            by[r["step"]] = r                                   # a replayed step after a resume: the last record counts
        order = [by[s] for s in sorted(by)]; last = order[-1]
        prog[run] = "final" if fin else f"step {last['step']}/{C['total_steps']} peak {last.get('peak_gib', 0):.0f}G"
        nonf = sum(1 for r in recs for k in ("loss", "ce", "kl", "P2", "P2_attn", "P2_inter")
                   if isinstance(r.get(k), float) and not math.isfinite(r[k]))
        if nonf:
            emit("ALERT", f"{run}: {nonf} non-finite loss values in metrics.jsonl — the stop rule", key=f"nonfinite:{run}")
        if len(order) >= 10:
            for k in ("ce", "P2"):
                f5 = sum(float(r.get(k) or 0) for r in order[:5]) / 5; l5 = sum(float(r.get(k) or 0) for r in order[-5:]) / 5
                if f5 > 0 and l5 > 1.25 * f5:
                    emit("ALERT", f"{run}: {k} rising — last-5 mean {l5:.3f} > 1.25 x first-5 {f5:.3f} (the stop rule)", key=f"rising:{run}:{k}")
        j = next((x for x in jobs.values() if x["name"] == f"cpt_{run}" and x["state"] == "RUNNING"), None)
        if j:
            mem = next((v for p, v in cfg["device_mem_gib"].items() if (j.get("partition") or "").startswith(p)), None)
            pk = float(last.get("peak_gib") or 0)
            if mem and pk > cfg["mem_warn_frac"] * mem:
                emit("WARN", f"{run}: peak {pk:.0f} GiB at step {last['step']} = {pk / mem:.0%} of the {j['partition']} device — the in-process "
                             f"leak; this segment may OOM", key=f"mem:{run}:{j['id']}:{last['step'] // 25}")
    return prog


def reads(cfg, st, emit):
    A = Path(cfg["durable"]) / "artifacts"; G = cfg["arm_groups"]; prog = {}
    for name, r in cfg["reads"].items():
        arms = G[r["arms"]] if isinstance(r["arms"], str) else r["arms"]; root = A / r["root"]; ok = 0
        for arm in arms:
            ok += all((root / arm / f).exists() for f in r.get("files", [])) and \
                  all(count_records(root / arm / t / "examples") >= n for t, n in r.get("records", []))
        extra = all(count_records(A / d) >= n for d, n in r.get("extra_records", []))
        prog[name] = ("READY " if name in st["ready"] else "") + f"{ok}/{len(arms)}" + ("" if extra else " +inputs")
        if ok == len(arms) and extra and name not in st["ready"]:
            st["ready"][name] = now_iso()
            emit("READY", f"{name}: {r['desc']} — every input of the {len(arms)} arms exists", key=f"ready:{name}")
    return prog


def summary(jobs, prog, rprog, first):
    w = [j for j in jobs.values() if j["watched"]]; c = Counter(j["state"] for j in w)
    run = [f"{short(j['name'])}@{(j.get('partition') or '')[:4]} {j.get('elapsed', '')}" for j in w if j["state"] == "RUNNING"]
    pend = Counter((j.get("reason") or "?") for j in w if j["state"] == "PENDING")
    other = Counter(j.get("partition") for j in jobs.values() if not j["watched"] and j["state"] == "RUNNING" and j["name"] != "dt006watch")
    return (("watcher started; " if first else "") + f"watched {dict(c)} | running: {', '.join(run) or '—'} | pending reasons {dict(pend)} | cells: "
            + ", ".join(f"{short(k)} {v}" for k, v in prog.items()) + " | reads: " + ", ".join(f"{k} {v}" for k, v in rprog.items())
            + (f" | other jobs of mine running (8B session): {dict(other)}" if other else ""))


def write_status(W, jobs, prog, rprog):
    w = sorted((j for j in jobs.values() if j["watched"]), key=lambda j: j["id"])
    lines = [f"DT-006 watcher status {now_iso()}", "", "live jobs:"]
    lines += [f"  {j['id']:>16} {j['name'][:58]:58} {j['state']:10} {j.get('elapsed', ''):>10} {(j.get('partition') or ''):11} "
              f"{j.get('reason') or j.get('node') or ''}" for j in w if j["state"] in LIVE]
    lines += ["", "finished jobs (last 40):"]
    lines += [f"  {j['id']:>16} {j['name'][:58]:58} {j.get('state_raw', j['state'])[:22]:22} {j.get('elapsed', ''):>10}"
              for j in [j for j in w if j["state"] in TERMINAL][-40:]]
    lines += ["", "cells:"] + [f"  {k}: {v}" for k, v in prog.items()] + ["", "reads:"] + [f"  {k}: {v}" for k, v in rprog.items()]
    (W / "status.txt.tmp").write_text("\n".join(lines) + "\n"); (W / "status.txt.tmp").replace(W / "status.txt")


# ------------------------------------------------------------------ one poll
def load_ack(W):
    p = W / "ack"
    return ({l.split("#")[0].strip() for l in p.read_text().splitlines()} - {""}) if p.exists() else set()


def lost_jobs(cfg, st, jobs, ack, emit):
    """A job last seen live that neither query returns any more. `sacct -S` skips jobs that were never eligible -- one cancelled while
    pending on a dependency, including Slurm's own cancel of an afterok dependent whose parent failed -- so it would vanish without an
    event. Look such jobs up by id (no time window) and merge what sacct knows, so the main loop sees the terminal state; a pending array
    record `<id>_[n]` counts as found when any element of its array is known. Absent on two consecutive good polls -> ALERT (INFO when
    acked), then tracked as GONE. A failing lookup changes nothing (rule 69)."""
    lost = sorted(jid for jid, s in st["jobs"].items() if s.get("state") in LIVE and jid not in jobs)
    if not lost:
        st.pop("absent", None); return
    sj = sh("sacct_j", ["sacct", "-X", "-n", "-P", "-j", ",".join(sorted({master(j) if "[" in j else j for j in lost})), "-o",
                        "JobID,JobName,State,Elapsed,ExitCode,Partition,NodeList,StdOut,StdErr,WorkDir"])
    if sj is None:
        return
    got = parse_sacct(sj); known = set(jobs) | set(got); absent = st.setdefault("absent", {})
    for jid in lost:
        if jid in got:
            j = jobs[jid] = got[jid]; j["watched"] = watched(cfg, j); absent.pop(jid, None); continue
        if "[" in jid and any(k.startswith(master(jid) + "_") and "[" not in k for k in known):
            st["jobs"][jid]["state"] = "SPLIT"; absent.pop(jid, None); continue        # the array record became its elements
        absent[jid] = absent.get(jid, 0) + 1
        if absent[jid] >= 2:
            nm = st["jobs"][jid].get("name", "?"); last = st["jobs"][jid].get("state")
            ok = jid in ack or master(jid) in ack or nm in ack
            emit("INFO" if ok else "ALERT", f"{nm} [{jid}] last seen {last}, now absent from squeue and sacct"
                 + (" — acknowledged" if ok else " — check it (cancelled before it was ever eligible?)"), key=f"gone:{jid}")
            st["jobs"][jid]["state"] = "GONE"; absent.pop(jid, None)
    for jid in [k for k in absent if k not in lost]:
        absent.pop(jid, None)


def poll(cfg, st, W, emit):
    sq = sh("squeue", ["squeue", "-u", USER, "-h", "-o", "%i|%j|%T|%M|%R|%P|%N"])
    sa = sh("sacct", ["sacct", "-u", USER, "-X", "-n", "-P", "-S", cfg["since"], "-o",
                      "JobID,JobName,State,Elapsed,ExitCode,Partition,NodeList,StdOut,StdErr,WorkDir"])
    if sq is None or sa is None:
        st["fails"] = st.get("fails", 0) + 1
        if st["fails"] >= 3:
            emit("ALERT", f"squeue / sacct failing for {st['fails']} consecutive polls — job states unknown", key=f"slurmfail:{int(time.time() // 3600)}")
        return
    st["fails"] = 0
    jobs = parse_sacct(sa)
    for jid, q in parse_squeue(sq).items():
        j = jobs.setdefault(jid, dict(q, stdout="", stderr="", workdir="", exit="", state_raw=q["state"]))
        j["reason"] = q["reason"]
        if j["state"] not in TERMINAL:
            j.update(state=q["state"], elapsed=q["elapsed"], partition=q["partition"] or j.get("partition", ""), node=q["node"])
    for j in jobs.values():
        j["watched"] = watched(cfg, j)
    ack = load_ack(W); first = not st.get("baseline")
    acked = lambda j: j["id"] in ack or master(j["id"]) in ack or j["name"] in ack
    lost_jobs(cfg, st, jobs, ack, emit)
    for jid, j in sorted(jobs.items()):
        if not j["watched"]:
            continue
        prev = st["jobs"].get(jid, {}).get("state"); cur = j["state"]; out, err = log_paths(cfg, j)
        head = f"{j['name']} [{jid}] {j.get('state_raw') or cur} {j.get('elapsed', '')} ({j.get('partition', '')} {j.get('node', '')})"
        if first:
            st["jobs"][jid] = {"name": j["name"], "state": cur}
            if cur in TERMINAL and cur != "COMPLETED":
                emit("INFO", f"baseline: {head}")
            continue
        if prev != cur:
            st["jobs"][jid] = {"name": j["name"], "state": cur}
            if cur == "RUNNING":
                emit("START", head)
            elif cur in TERMINAL:
                if acked(j):
                    emit("INFO", f"{head} — acknowledged")
                elif cur != "COMPLETED":
                    emit("ALERT", f"{head} — {signature(out, err)}")
                else:
                    try:
                        ok, note = verify(cfg, j, out, jobs)
                    except Exception as e:                         # a verifier bug must not silence the job
                        ok, note = False, f"verifier error {type(e).__name__}: {e}"
                    emit("DONE" if ok else "ALERT", f"{head} — {'' if ok else 'COMPLETED but '}{note}")
        if cur == "PENDING" and any(b in (j.get("reason") or "") for b in BAD_PENDING) and not acked(j):
            emit("ALERT", f"{j['name']} [{jid}] pending on '{j['reason']}' — it will not start by itself", key=f"pend:{jid}:{j['reason']}")
        if cur == "RUNNING":
            mt = max((os.path.getmtime(p) for p in (out, err) if p and os.path.isfile(p)), default=None)
            if mt and (time.time() - mt) / 60 > cfg["stall_min"]:
                emit("WARN", f"{j['name']} [{jid}] RUNNING but its logs have been silent for {(time.time() - mt) / 60:.0f} min — last line: "
                             f"{(tail(out)[-1:] or [''])[0][:160]}", key=f"stall:{jid}:{int(mt)}")
    prog = health(cfg, jobs, emit); rprog = reads(cfg, st, emit)
    if first or time.time() - st.get("last_status", 0) >= cfg["status_every_s"]:
        st["last_status"] = time.time(); emit("STATUS", summary(jobs, prog, rprog, first))
    st["baseline"] = True
    write_status(W, jobs, prog, rprog)
    live = [j for j in jobs.values() if j["watched"] and j["state"] in LIVE]
    if live:
        st["idle_since"] = None
    else:
        st["idle_since"] = st.get("idle_since") or time.time()
        if time.time() - st["idle_since"] > cfg["idle_exit_h"] * 3600:
            emit("STATUS", f"no watched job pending or running for {cfg['idle_exit_h']} h — the watcher exits (remove EXITED and resubmit to restart)")
            (W / "EXITED").touch(); st["exit"] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--until", type=float, default=0); ap.add_argument("--once", action="store_true")
    a = ap.parse_args(); W = Path(a.dir); W.mkdir(parents=True, exist_ok=True)
    p = W / "state.json"
    st = json.loads(p.read_text()) if p.exists() else {"jobs": {}, "emitted": [], "ready": {}, "last_status": 0, "fails": 0}
    seen = set(st.get("emitted", []))

    def emit(level, text, key=None):
        if key:
            if key in seen:
                return
            seen.add(key)
        with open(W / "events.log", "a") as f:
            f.write(f"{now_iso()} {level} {text}".replace("\n", " ")[:1500] + "\n")

    while True:
        cfg = json.loads((W / "config.json").read_text())
        try:
            poll(cfg, st, W, emit)
        except Exception as e:                                     # keep watching; report the watcher's own failure
            emit("ALERT", f"watcher poll error {type(e).__name__}: {e}", key=f"pollerr:{type(e).__name__}:{int(time.time() // 3600)}")
        st["emitted"] = sorted(seen)
        (W / "state.json.tmp").write_text(json.dumps(st, indent=1)); (W / "state.json.tmp").replace(p)
        (W / "heartbeat").write_text(now_iso() + "\n")
        if a.once or st.get("exit") or (W / "STOP").exists():
            break
        if a.until and time.time() + cfg["poll_s"] > a.until:
            emit("INFO", "segment wall reached; the successor job continues"); break
        time.sleep(cfg["poll_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
