#!/usr/bin/env python3
"""DT-004 B1 -- watcher for one output root shared by forward SHARD jobs (ef_intervene_generate.py --shard I/N, started before
claims existed: they build their to-do list once and never re-check) and CLAIM workers (--claim --slot-order reverse). Every poll,
per regime:
  * for each running SHARD job (name dt004b1_<regime>_<i>): from its log's last "[n/T] case cond arm" line and the slot order
    (its shard's cases x conds x arms, skipping slots that were complete before the job started) predict the slot it is generating;
    if that slot's files now exist (a CLAIM worker wrote them) or a CLAIM worker holds its claim, the SHARD job would duplicate work
    from here on -> scancel it; otherwise hold that slot's claim for it (owner "shardjob:<id>"), so no CLAIM worker takes it;
    claims held for SHARD jobs on slots that are now complete are released;
  * when all slots exist (cases x conds x arms x n rows; B1 = 19 x 2 x 11 x 4 = 1,672 files per regime) -> scancel every job of the regime (SHARD and CLAIM workers);
  * when the regime is incomplete and no job of it is running or pending for two polls -> submit --respawn CLAIM workers.
Exits when every regime is complete. Logs one line per action and a status line every --status-every polls. No generation text is
read (file existence and modification times only).

  sbatch -p cpu -t 24:00:00 -J dt004b1watch --wrap "python scripts/dt004/b1_watch.py --root $A/REBUTTAL/B1 --cases ... --ledger ..."
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rebuttal"))
import ef_claims as C                       # noqa: E402

LINE = re.compile(r"\[(\d+)/(\d+)\] (\S+) (\S+) (\S+):")


def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def squeue(user):
    """The user's jobs, or None when squeue failed (a failed poll must not read as "no jobs")."""
    r = subprocess.run(["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%S"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    jobs = []
    for l in r.stdout.splitlines():
        jid, name, state, start = l.split("|")
        jobs.append({"id": jid, "name": name, "state": state, "start": start})
    return jobs


def start_epoch(s):
    try:
        return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def owner_of(p):
    try:
        return json.loads(Path(p).read_text() or "{}").get("owner", "")
    except (OSError, ValueError):
        return ""


def decide(done, held, tag):
    """What to do about a SHARD job's predicted current slot. `tag` = "shardjob:<id>", `held` = the claim's owner ("" if none).
    done + held by this job's own claim -> the job finished the slot itself and its log line is not visible yet: the slot files
    are closed after writing and visible at once, but the Slurm log stays open on the job's node and its appended lines reach
    NFS with writeback delay (10 s and 2 s on the two cancels of 2026-10-23 22:21 / 22:30, prefill_0 and decode_2): KEEP the
    claim (the finished-slot loop releases it once the log line shows) and wait. done otherwise, or held by a CLAIM worker ->
    another worker did / does it: cancel the job. Not held -> claim it for the job; held by this job -> keep the claim fresh;
    held by another shard tag (an ended job) -> wait for the orphan sweep."""
    if done:
        return "wait" if held == tag else "cancel"
    if held and not held.startswith("shardjob:"):
        return "cancel"
    if not held:
        return "claim"
    return "touch" if held == tag else "wait"


def orphaned(owner, live_ids):
    """True when a claim's owner is a job that no longer exists (neither running nor pending): "shardjob:<id>" (held by this watcher
    for a SHARD job) or a CLAIM worker's "host:pid:<jobid>". 2026-10-24: a devel worker hit its wall limit mid-slot at 02:27 and its
    claim blocked the regime's last slot until the 45-min stale takeover, after every other worker had exited."""
    if owner.startswith("shardjob:"):
        return owner.split(":", 1)[1] not in live_ids
    parts = owner.split(":")
    return len(parts) == 3 and parts[2] not in ("", "-") and parts[2] not in live_ids


def done_before(out, slot, n, t):
    fs = C.slot_files(out, slot[2], slot[1], slot[0], n)
    return all(f.exists() for f in fs) and max(f.stat().st_mtime for f in fs) < t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="REBUTTAL/B1 (holds dev_teacher_<regime>/)")
    ap.add_argument("--regimes", default="prefill,decode"); ap.add_argument("--cases", required=True); ap.add_argument("--ledger", required=True)
    ap.add_argument("--n-samples", type=int, default=4); ap.add_argument("--conds", default="original,flipped"); ap.add_argument("--n-shards", type=int, default=5)
    ap.add_argument("--logdir", default=f"/scratch/{os.environ.get('USER', '')}/mistill/slurmlogs"); ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--stale", type=float, default=2700); ap.add_argument("--status-every", type=int, default=15)
    ap.add_argument("--respawn", type=int, default=4); ap.add_argument("--sbatch", default="scripts/dt004/dt004_b1_teacher.sbatch")
    ap.add_argument("--dry-run", action="store_true", help="report what would be done; cancel / claim / submit nothing")
    ap.add_argument("--once", action="store_true", help="one poll, then exit (with --dry-run: a check against the live directories)")
    a = ap.parse_args()
    from ef_common import load_cases                 # numpy; imported here so decide() stays standard-library for the tests
    user = os.environ["USER"]
    cases = [c["case_id"] for c in load_cases(a.cases, a.ledger, True)]
    conds = [c for c in a.conds.split(",") if c]
    regimes = [r for r in a.regimes.split(",") if r]
    outs = {r: Path(a.root) / f"dev_teacher_{r}" for r in regimes}
    arms = {r: json.loads((outs[r] / "config.json").read_text())["arms"] for r in regimes}
    allslots = {r: [(c, cd, ar) for c in cases for cd in conds for ar in arms[r]] for r in regimes}
    complete, idle, poll = set(), {r: 0 for r in regimes}, 0
    log(f"watching {regimes}: {len(cases)} cases x {len(conds)} conds x {len(arms[regimes[0]])} arms = {len(allslots[regimes[0]])} slots per regime; dry run {a.dry_run}")
    while len(complete) < len(regimes):
        jobs = squeue(user)
        if jobs is None:
            log("squeue failed; skipping this poll"); time.sleep(a.poll); continue
        poll += 1
        running = {j["id"] for j in jobs if j["state"] == "RUNNING"}
        live_ids = {j["id"] for j in jobs}
        for r in regimes:
            if r in complete:
                continue
            out = outs[r]
            ndone = sum(C.slot_done(out, ar, cd, c, a.n_samples) for c, cd, ar in allslots[r])
            mine = [j for j in jobs if j["name"].startswith(("dt004b1_" + r, "dt004b1w_" + r))]
            if ndone == len(allslots[r]):
                ids = [j["id"] for j in mine]
                log(f"{r}: COMPLETE ({ndone} slots = {ndone * a.n_samples} files); cancelling {len(ids)} jobs {ids}")
                if ids and not a.dry_run:
                    subprocess.run(["scancel", *ids])
                complete.add(r); continue
            for j in mine:
                m = re.fullmatch(r"dt004b1_" + r + r"_(\d+)", j["name"])
                if not m or j["state"] != "RUNNING":
                    continue
                si = int(m.group(1)); t0 = start_epoch(j["start"]) or 0
                seq = [(c, cd, ar) for c in cases[si::a.n_shards] for cd in conds for ar in arms[r]]
                last = -1
                lp = Path(a.logdir) / f"{j['name']}.{j['id']}.out"
                if lp.exists():
                    for l in lp.read_text(errors="replace").splitlines():
                        mm = LINE.search(l)
                        if mm and (mm.group(3), mm.group(4), mm.group(5)) in seq:
                            last = max(last, seq.index((mm.group(3), mm.group(4), mm.group(5))))
                cur = next((s for s in seq[last + 1:] if not done_before(out, s, a.n_samples, t0)), None)
                for s in seq[: last + 1]:                         # release claims held for this job on finished slots
                    p = C.claim_path(out, s[2], s[1], s[0])
                    if owner_of(p) == f"shardjob:{j['id']}" and C.slot_done(out, s[2], s[1], s[0], a.n_samples) and not a.dry_run:
                        C.release(p)
                if cur is None:
                    continue
                p = C.claim_path(out, cur[2], cur[1], cur[0])
                held = owner_of(p); tag = f"shardjob:{j['id']}"
                done = C.slot_done(out, cur[2], cur[1], cur[0], a.n_samples)
                act = decide(done, held, tag)
                if act == "cancel":
                    log(f"{r}: shard job {j['name']} ({j['id']}) is on {cur}, which {'is done' if done else 'is held'} by another worker ({held or 'claim released'}) -> cancel")
                    if not a.dry_run:
                        subprocess.run(["scancel", j["id"]])
                elif act == "claim":
                    if a.dry_run:
                        log(f"{r}: (dry run) would hold {cur} for shard job {j['name']} ({j['id']})")
                    elif C.try_claim(p, tag, a.stale):
                        log(f"{r}: holding {cur} for shard job {j['name']} ({j['id']})")
                elif act == "touch" and not a.dry_run:
                    C.touch_claim(p)
            cdir = out / ".claims"                                # a job that ended (wall limit, cancel) leaves its claim: release it
            for p in (cdir.glob("*.claim") if cdir.is_dir() else []):
                o = owner_of(p)
                if C._is_done(p):
                    continue                                      # a done marker stays (ef_claims.mark_done)
                if o and orphaned(o, live_ids if not o.startswith("shardjob:") else running) and not a.dry_run:
                    log(f"{r}: releasing {p.name} held by ended job {o}"); C.release(p)
            live = [j for j in mine if j["state"] in ("RUNNING", "PENDING", "CONFIGURING")]
            idle[r] = 0 if live else idle[r] + 1
            if idle[r] >= 2 and a.respawn:
                log(f"{r}: incomplete ({ndone} / {len(allslots[r])}) and no job for two polls -> submitting {a.respawn} claim workers")
                for k in range(a.respawn):
                    if not a.dry_run:
                        env = dict(os.environ, REGIME=r, STOP="84600", CLAIM="1", SLOT_ORDER="reverse")
                        subprocess.run(["sbatch", "-p", "rtx-batch", "-t", "24:00:00", "-J", f"dt004b1w_{r}_r{k}", "--export=ALL", a.sbatch], env=env)
                idle[r] = 0
            if poll % a.status_every == 1 or a.once:
                log(f"{r}: {ndone} / {len(allslots[r])} slots; jobs {[(j['name'], j['state']) for j in mine]}")
        if a.once:
            return 0
        if len(complete) < len(regimes):
            time.sleep(a.poll)
    log("B1_WATCH_ALL_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
