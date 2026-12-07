#!/usr/bin/env python3
"""DT-003 A1 Stage 5b: the EF-conf (primary confirmation) cohort, as a guarded, staged pipeline.

NOTHING here runs before the Stage 5 lock. The lock is memo A1 §1b in the paper repo (stamp); `lock` verifies that commit
(it must touch reviews/results/A1-evidence-flip.md and mention §1b) and writes artifacts/REBUTTAL/A1/LOCK.json with the
locked values. Every other stage refuses to run without LOCK.json and reads its values from it (one source of truth):
n_notes, max_p2c, max_cases_per_patient, irrelevant_mode, cap (max new tokens), n_samples, retrain_retriever, b_source,
tabular, curated_pairs, max_partners. `--dry-run` prints the exact commands without touching data (allowed before the lock).

Stages, in order (memo A1 §1.1 EF-conf row; PLAN §3.2, §5, §6 Stage 5b):
  lock        laptop: verify the §1b commit in the stamp repo -> LOCK.json (committed to this repo)
  draw        AICR CPU (srun -p cpu): build_dt_corpus.py --exclude tr006 --exclude dt (notes AND subjects) --n-train 0
              --n-test <n_notes> --id-prefix efc -> data/mimic4/ef_conf_corpus; then the patient-level disjointness
              assertion against tr006 / tr006k / dt / dtk (notes and subjects; one note per subject) -> cohort_draw.json
  retriever   AICR GPU sbatch (optional, LOCK.retrain_retriever): rt003_retriever.sbatch with the EF-conf subjects excluded
              -> artifacts/RT-003e (the shortlist retriever has then never seen these patients' codes)
  shortlist   AICR GPU sbatch: build_shortlist.sbatch SRC=ef_conf_corpus OUT_NAME=ef_conf_src (K 1000 + top-200 siblings, nodx)
  screen      GPU sbatch (AICR rtx-devel or Explorer multigpu): slurm/ef_screen.sbatch -> artifacts/TR-010e (teacher Qwen3-14B,
              vLLM, TR-008's decoding, YaRN x2; packed to examples/<ex>/{trace.txt, record.json}); screen output only
  cases       AICR CPU: ef_build_cases.py on ef_conf_src / TR-010e under the LOCKED rule (Excludes1 B, curated pairs first,
              max-p2c, one case per patient, irrelevant mode) -> REBUTTAL/A1/efconf_prop + sets ef_confp_*; then
              ef_author_export.py -> the authoring dirs (the author writes every flipped note; hashes frozen)
  authored    AICR CPU: ef_build_cases.py --flip-source authored -> REBUTTAL/A1/efconf + sets ef_conf_*; the approval ledger
              (ids and decisions only) for the author; then `freeze` copies the decided ledger with its md5 and writes the
              manifest row (cohort_row.json). Only after that: Stages 6 / 7 on the approved cases.

  python scripts/rebuttal/ef_build_cohort.py lock --stamp-repo ~/research/drafts/stamp --commit <sha> --n-notes 300 ...
  python scripts/rebuttal/ef_build_cohort.py draw [--dry-run]        # on AICR, inside srun -p cpu
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK_KEYS = ("n_notes", "max_p2c", "max_cases_per_patient", "irrelevant_mode", "cap", "n_samples", "retrain_retriever",
             "b_source", "tabular", "curated_pairs", "max_partners")


def durable():
    d = os.environ.get("MISTILL_DURABLE")
    if not d:
        sys.exit("set MISTILL_DURABLE (source slurm/site-aicr.sh)")
    return Path(d)


def lock_path():
    return REPO / "artifacts" / "REBUTTAL" / "A1" / "LOCK.json"


def read_lock(dry):
    p = lock_path()
    if not p.exists():
        if dry:
            print(f"[dry-run] no {p} yet -- commands shown with the defaults; nothing runs")
            return {"n_notes": 300, "max_p2c": 20, "max_cases_per_patient": 1, "irrelevant_mode": "swap", "cap": 16384, "n_samples": 4,
                    "retrain_retriever": True, "b_source": "excludes1", "tabular": "data/icd10cm/icd10cm-tabular-2026.xml", "curated_pairs": "",
                    "max_partners": 10, "commit": "<LOCK>"}
        sys.exit(f"ef_build_cohort: refusing -- {p} does not exist (the Stage 5 lock, memo A1 §1b, has not been written). Exit 3.")
    return json.loads(p.read_text())


def sh(cmd, dry, cwd=None, check=True):
    print("$ " + cmd, flush=True)
    if dry:
        return ""
    r = subprocess.run(cmd, shell=True, cwd=cwd or REPO, text=True, capture_output=True)
    sys.stdout.write(r.stdout[-4000:]); sys.stderr.write(r.stderr[-4000:])
    if check and r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {cmd}")
    return r.stdout


def manifest(d):
    p = Path(d) / "manifest.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


# ----------------------------------------------------------------------------------------------------------- lock
def stage_lock(a):
    repo = Path(a.stamp_repo).expanduser()
    show = subprocess.run(["git", "-C", str(repo), "show", "--stat", "--format=%H%n%ci%n%s%n%b", a.commit], capture_output=True, text=True)
    if show.returncode != 0:
        sys.exit(f"lock: {a.commit} is not a commit in {repo}")
    txt = show.stdout
    if "reviews/results/A1-evidence-flip.md" not in txt:
        sys.exit("lock: the commit does not touch reviews/results/A1-evidence-flip.md")
    full = subprocess.run(["git", "-C", str(repo), "show", a.commit], capture_output=True, text=True).stdout
    if "1b" not in full:
        sys.exit("lock: the commit's diff does not mention §1b")
    lock = {k: getattr(a, k) for k in LOCK_KEYS}
    lock.update({"commit": txt.splitlines()[0], "commit_date": txt.splitlines()[1], "commit_subject": txt.splitlines()[2],
                 "stamp_repo": str(repo), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "by": "ef_build_cohort.py lock"})
    p = lock_path(); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not a.force:
        sys.exit(f"lock: {p} exists; the lock is written once (use --force only to correct a typo before any draw)")
    p.write_text(json.dumps(lock, indent=1))
    print(f"LOCK written: {p}\n{json.dumps(lock, indent=1)}")


# ----------------------------------------------------------------------------------------------------------- draw
def stage_draw(a, lock):
    D = durable(); data = D / "data" / "mimic4"; out = data / "ef_conf_corpus"
    if out.exists() and any(out.iterdir()) and not a.dry_run:
        sys.exit(f"draw: {out} exists -- the cohort is drawn once; refusing")
    # build_mimic_trace_set_v2 imports simple_icd_10_cm, which the locked cluster env does not carry (the DT corpus was built on the
    # laptop): it lives in $MISTILL_DURABLE/envs/extras (pip --target), prepended to PYTHONPATH for this one command only
    extras = os.environ.get("EF_EXTRA_PYTHONPATH", str(D / "envs" / "extras"))
    cmd = (f"PYTHONPATH={extras}:${{PYTHONPATH:-}} python scripts/build_dt_corpus.py --csv {data}/raw/mimic4_demo/mimic4_icd10_full.csv "
           f"--exclude {data}/tr006 --exclude {data}/dt --out {out} --n-train 0 --n-test {lock['n_notes']} --id-prefix efc")
    sh(cmd, a.dry_run)
    if a.dry_run:
        print("[dry-run] then: the disjointness assertion against tr006 / tr006k / dt / dtk (notes and subjects) -> cohort_draw.json"); return
    new = manifest(out)
    old = {n: manifest(data / n) for n in ("tr006", "tr006k", "dt", "dtk")}
    new_notes = {m["note_id"] for m in new}; new_subj = {int(m["subject_id"]) for m in new}
    report = {"n_notes": len(new), "n_subjects": len(new_subj), "one_note_per_subject": len(new_notes) == len(new_subj) == len(new), "overlaps": {}}
    for n, ms in old.items():
        on = new_notes & {m["note_id"] for m in ms}
        os_ = new_subj & {int(m["subject_id"]) for m in ms if "subject_id" in m}
        report["overlaps"][n] = {"notes": sorted(on), "subjects": sorted(os_), "rows_checked": len(ms)}
    bad = [n for n, v in report["overlaps"].items() if v["notes"] or v["subjects"]]
    report["disjoint"] = not bad and report["one_note_per_subject"]
    report["manifest_sha256"] = hashlib.sha256((out / "manifest.jsonl").read_bytes()).hexdigest()
    report["lock_commit"] = lock.get("commit"); report["drawn_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "cohort_draw.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "overlaps"}, indent=1))
    if not report["disjoint"]:
        sys.exit(f"draw: DISJOINTNESS FAILED against {bad} -- do not proceed; see {out}/cohort_draw.json")
    print(f"draw OK: {len(new)} notes / {len(new_subj)} subjects, disjoint from tr006 / tr006k / dt / dtk (notes + subjects); subjects.json "
          f"= {len(json.loads((out / 'subjects.json').read_text()))} excluded subjects for the retriever")


# ----------------------------------------------------------------------------------------------------------- GPU stages (sbatch)
def stage_retriever(a, lock):
    D = durable()
    if not lock["retrain_retriever"]:
        print("retriever: LOCK says reuse RT-003 (disclosed: it was trained with tr006 + dt subjects excluded, not the EF-conf subjects)"); return
    cmd = (f"RDIR={D}/artifacts/RT-003e/retriever OUT_DIR={D}/artifacts/RT-003e EXCLUDE_SUBJECTS={D}/data/mimic4/ef_conf_corpus/subjects.json "
           f"sbatch slurm/rt003_retriever.sbatch")
    sh(cmd, a.dry_run)


def stage_shortlist(a, lock):
    D = durable(); rt = "RT-003e" if lock["retrain_retriever"] else "RT-003"
    if not a.dry_run and not (D / "artifacts" / rt / "retriever" / "head.pt").exists():
        sys.exit(f"shortlist: {rt}/retriever/head.pt missing (run `retriever` first and wait for it)")
    sh(f"SRC=ef_conf_corpus OUT_NAME=ef_conf_src ARM_FILTER=nodx RETRIEVER={rt} sbatch slurm/build_shortlist.sbatch", a.dry_run)


def stage_screen(a, lock):
    D = durable()
    if not a.dry_run and not (D / "data" / "mimic4" / "ef_conf_src" / "manifest.jsonl").exists():
        sys.exit("screen: data/mimic4/ef_conf_src missing (run `shortlist` first)")
    part = a.sbatch_args or ""
    sh(f"DATA=ef_conf_src RUN=TR-010e MAX_NEW={lock['cap']} sbatch {part} slurm/ef_screen.sbatch", a.dry_run)


# ----------------------------------------------------------------------------------------------------------- cases / authored / freeze
def cases_cmd(D, lock, out_tag, prefix, extra):
    cur = f" --curated-pairs {lock['curated_pairs']}" if lock.get("curated_pairs") else ""
    return (f"python scripts/rebuttal/ef_build_cases.py --data {D}/data/mimic4/ef_conf_src --run-dir {D}/artifacts/TR-010e --tokenizer {D}/models/Qwen3-14B "
            f"--out-data {D}/data/mimic4 --set-prefix {prefix} --out {D}/artifacts/REBUTTAL/A1/{out_tag} --max-p2c {lock['max_p2c']} --event-mode char "
            f"--max-cases-per-patient {lock['max_cases_per_patient']} --irrelevant-mode {lock['irrelevant_mode']} --b-source {lock['b_source']} "
            f"--tabular {D}/{lock['tabular']}{cur} --max-partners {lock['max_partners']}{extra}")


def stage_cases(a, lock):
    D = durable()
    if not a.dry_run and not (D / "artifacts" / "TR-010e" / "examples").exists():
        sys.exit("cases: artifacts/TR-010e/examples missing (run `screen` and wait for the pack)")
    sh(cases_cmd(D, lock, "efconf_prop", "ef_confp", " --cohort EF-conf-proposals"), a.dry_run)
    tab = f" --tabular {D}/{lock['tabular']}" if lock.get("tabular") else ""
    sh(f"python scripts/rebuttal/ef_author_export.py --cases {D}/artifacts/REBUTTAL/A1/efconf_prop --sets {D}/data/mimic4 --prefix ef_confp{tab} "
       f"--out {D}/artifacts/REBUTTAL/A1/efconf_prop/authored", a.dry_run)
    print("cases: the author now writes note_flipped.txt for every exported case (or leaves it identical = excluded with a reason in the ledger); "
          "then `authored`.")


def selection_manifest(prop, k):
    """The exact first-k proposals in draw order from efconf_prop/cases.jsonl: {k, cases: [{case_id, example_id, A, B}], cases_sha256, n_proposals}."""
    txt = (prop / "cases.jsonl").read_bytes()
    rows = [json.loads(l) for l in txt.decode().splitlines() if l.strip()]
    return {"k": k, "cases": [{"case_id": r["case_id"], "example_id": r["example_id"], "A": r["A"], "B": r["B"]} for r in rows[:k]],
            "cases_sha256": hashlib.sha256(txt).hexdigest(), "n_proposals": len(rows)}


def stage_authored(a, lock):
    D = durable(); prop = D / "artifacts" / "REBUTTAL" / "A1" / "efconf_prop"; auth = prop / "authored"
    if not a.limit_cases:
        sys.exit("authored: --limit-cases K is required (the user's K, memo A1 §1b.1): the selection manifest binds the build to the first K proposals")
    if not a.dry_run:
        if not (auth / "FROZEN.txt").exists():
            sys.exit("authored: efconf_prop/authored/FROZEN.txt missing -- run scripts/rebuttal/plan3/ef_freeze_authored.sh first")
        r = subprocess.run("sha256sum -c --quiet FROZEN.txt", shell=True, cwd=auth, text=True, capture_output=True)
        if r.returncode != 0:                                  # nothing may change after the freeze
            sys.exit("authored: FROZEN.txt does not match the authored files:\n" + (r.stdout + r.stderr)[-2000:])
    man = selection_manifest(prop, a.limit_cases); sel_p = prop / f"selection_first_{a.limit_cases}.json"
    if sel_p.exists():
        old = json.loads(sel_p.read_text())
        if any(old.get(k) != man[k] for k in ("k", "cases", "cases_sha256")):
            sys.exit(f"authored: {sel_p.name} exists and differs from the current first-{a.limit_cases} proposals -- the selection is fixed once; investigate before touching it")
    elif not a.dry_run:
        man["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); sel_p.write_text(json.dumps(man, indent=1))
    print(f"authored: selection = the first {len(man['cases'])} of {man['n_proposals']} proposals in draw order ({sel_p.name}); {man['n_proposals'] - len(man['cases'])} not reached")
    extra = f" --flip-source authored --authored-dir {auth} --cohort EF-conf --selection-file {sel_p}"
    sh(cases_cmd(D, lock, "efconf", "ef_conf", extra), a.dry_run)
    print("authored: the author fills REBUTTAL/A1/efconf/approval_ledger.csv (decision, reason_code, date); then `freeze`.")


def stage_freeze(a, lock):
    """Freeze the approval ledger (memo A1 §1b.1, 2026-10-18, incl. the user's re-reviews of f3e6bd6 and 5901058). Identities, not counts: the
    build row must name its selection manifest (the exact first-K proposals, bound to efconf_prop/cases.jsonl by sha256); the ledger's
    (case_id, A, B) set must equal the selection with no missing or extra row; built cases are a subset of the selection; every row
    accept / exclude, every exclusion with a reason code, every accepted case built with all four condition sets; not reached = the
    unselected proposal identities. Refuses otherwise. cohort_row.json = the build row + the freeze fields."""
    import csv
    D = durable(); tag = D / "artifacts" / "REBUTTAL" / "A1" / "efconf"; led = tag / "approval_ledger.csv"
    prop = D / "artifacts" / "REBUTTAL" / "A1" / "efconf_prop"; sets_dir = D / "data" / "mimic4"
    if a.dry_run:
        print(f"[dry-run] freeze: validate {led} against the selection manifest (identities), decisions, reason codes, built artifacts -> approval_ledger.frozen-<ts>.csv + md5; cohort_row.json"); return
    problems = []
    if not (tag / "cohort_row.json").exists():
        sys.exit("freeze REFUSED: efconf/cohort_row.json (the authored build's row) is missing")
    prev = json.loads((tag / "cohort_row.json").read_text())
    for key in ("selection_file", "reviewed", "n_selected"):
        if prev.get(key) is None:
            problems.append(f"the build row lacks '{key}' (rebuild with `authored --limit-cases K`)")
    sel_p = Path(prev["selection_file"]) if prev.get("selection_file") else None
    if sel_p is None or not sel_p.exists():
        sys.exit("freeze REFUSED: the selection manifest named by the build row is missing" + (f" ({sel_p})" if sel_p else "") + "\n  " + "\n  ".join(problems))
    sel = json.loads(sel_p.read_text()); sel_cases = sel.get("cases", []); sel_ids = {c["case_id"]: c for c in sel_cases}
    if len(sel_ids) != len(sel_cases):
        problems.append("duplicate case ids in the selection manifest")
    if sel.get("k") != len(sel_cases):
        problems.append(f"selection k {sel.get('k')} != {len(sel_cases)} proposals listed")
    ptxt = (prop / "cases.jsonl").read_bytes()
    if hashlib.sha256(ptxt).hexdigest() != sel.get("cases_sha256"):
        problems.append("efconf_prop/cases.jsonl changed since the selection manifest was written (sha256 mismatch)")
    prop_rows = [json.loads(l) for l in ptxt.decode().splitlines() if l.strip()]; prop_ids = {r["case_id"] for r in prop_rows}
    psha = hashlib.sha256(ptxt).hexdigest()
    if prev.get("selection_cases_sha256") != psha:                       # the build must have used THIS selection of THIS proposals file
        problems.append("the build row's selection_cases_sha256 differs from the current proposals file (the build did not use this selection, or the file changed)")
    expect = [{"case_id": r["case_id"], "example_id": r["example_id"], "A": r["A"], "B": r["B"]} for r in prop_rows[: len(sel_cases)]]
    got = [{k: c.get(k) for k in ("case_id", "example_id", "A", "B")} for c in sel_cases]
    if got != expect:                                                    # the manifest is re-derived from the verified file, never trusted
        bad = [i for i, (g, e) in enumerate(zip(got, expect)) if g != e][:3]
        problems.append(f"the selection manifest does not equal the first {len(sel_cases)} proposals of the verified file (first differing positions {bad})")
    prow = json.loads((prop / "cohort_row.json").read_text()) if (prop / "cohort_row.json").exists() else {}
    if prow.get("final_cases") is None:
        problems.append("efconf_prop/cohort_row.json lacks final_cases")
    elif prow["final_cases"] != len(prop_rows):
        problems.append(f"proposals: cohort_row final_cases {prow['final_cases']} != cases.jsonl rows {len(prop_rows)}")
    not_prop = sorted(set(sel_ids) - prop_ids)
    if not_prop:
        problems.append(f"{len(not_prop)} selected ids are not proposals: {not_prop[:3]}")
    unselected = sorted(prop_ids - set(sel_ids)); not_reached = len(unselected)
    with open(led, newline="") as f:
        rows = list(csv.DictReader(f))
    dec = {}
    for r in rows:
        if r["case_id"] in dec:
            problems.append(f"{r['case_id']}: duplicate ledger row")
        dec[r["case_id"]] = r
    missing = sorted(set(sel_ids) - set(dec)); extra = sorted(set(dec) - set(sel_ids))
    if missing:
        problems.append(f"{len(missing)} selected proposals have no ledger row: {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} ledger rows are not selected proposals: {extra[:3]}")
    built = {json.loads(l)["case_id"] for l in (tag / "cases.jsonl").read_text().splitlines() if l.strip()} if (tag / "cases.jsonl").exists() else set()
    not_sel_built = sorted(built - set(sel_ids))
    if not_sel_built:
        problems.append(f"{len(not_sel_built)} built cases are not selected proposals: {not_sel_built[:3]}")
    acc = exc = 0
    for cid, r in dec.items():
        s_ = sel_ids.get(cid)
        if s_ and (r.get("A", "").strip(), r.get("B", "").strip()) != (s_["A"], s_["B"]):
            problems.append(f"{cid}: ledger A / B differ from the selection")
        d = r.get("decision", "").strip().lower(); rc = r.get("reason_code", "").strip()
        if d == "accept":
            acc += 1
            if cid not in built:
                problems.append(f"{cid}: accepted but not built")
            for cond in ("original", "flipped", "irrelevant", "order"):
                if not (sets_dir / f"ef_conf_{cond}" / cid / "note.txt").exists():
                    problems.append(f"{cid}: accepted, set ef_conf_{cond} missing")
        elif d == "exclude":
            exc += 1
            if not rc:
                problems.append(f"{cid}: exclude without a reason code")
        else:
            problems.append(f"{cid}: decision '{d}' (accept / exclude required)")
    n_rev = len(rows)
    if n_rev != len(sel_cases):
        problems.append(f"ledger rows {n_rev} != selected proposals {len(sel_cases)}")
    if prev.get("reviewed") is not None and prev["reviewed"] != n_rev:
        problems.append(f"ledger rows {n_rev} != the build's reviewed count {prev['reviewed']}")
    if prev.get("n_selected") is not None and prev["n_selected"] != len(sel_cases):
        problems.append(f"the build's n_selected {prev['n_selected']} != the manifest's {len(sel_cases)}")
    if acc + exc != n_rev:
        problems.append(f"accepted {acc} + excluded {exc} != rows {n_rev}")
    if prow.get("final_cases") is not None and len(sel_cases) + not_reached != prow["final_cases"]:
        problems.append(f"selected {len(sel_cases)} + not reached {not_reached} != proposals {prow['final_cases']}")
    if problems:
        sys.exit("freeze REFUSED:\n  " + "\n  ".join(problems[:20]) + (f"\n  ... {len(problems)} problems in all" if len(problems) > 20 else ""))
    ts = time.strftime("%Y%m%dT%H%M"); dst = tag / f"approval_ledger.frozen-{ts}.csv"; shutil.copy2(led, dst)
    md5 = hashlib.md5(led.read_bytes()).hexdigest(); fz = prop / "authored" / "FROZEN.txt"
    row = {**prev, "cohort": "EF-conf", "frozen_ledger": dst.name, "ledger_md5": md5,
           "selection_file": str(sel_p), "selection_cases_sha256": sel.get("cases_sha256"),
           "n_reviewed": n_rev, "n_built": len(built), "n_accepted": acc, "n_excluded": exc, "n_author_unchanged": prev.get("author_unchanged"),
           "proposals_total": len(prop_rows), "authoring_limit": len(sel_cases), "not_reached": not_reached,
           "not_reached_ids_sha256": hashlib.sha256("\n".join(unselected).encode()).hexdigest()[:16],
           "reconciled": {"accepted_plus_excluded": acc + exc, "selected_plus_not_reached": len(sel_cases) + not_reached},
           "authored_frozen_sha256": hashlib.sha256(fz.read_bytes()).hexdigest()[:16] if fz.exists() else None,
           "lock_commit": lock.get("commit"), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (tag / "cohort_row.json").write_text(json.dumps(row, indent=1))
    print(json.dumps(row, indent=1)); print("freeze OK -- fill the §1.1 manifest row from cohort_row.json; Stages 6 / 7 may start on the accepted cases.")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("lock", "draw", "retriever", "shortlist", "screen", "cases", "authored", "freeze"))
    ap.add_argument("--limit-cases", type=int, default=0, help="authored: build only the first K proposals in draw (case-id) order; proposals K+1.. are 'not reached' (the user's decision before any authoring; dated §1b.1 amendment)")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--sbatch-args", default="", help="screen: e.g. '-p multigpu --gres=gpu:h200:1 --time=06:00:00' on Explorer")
    g = ap.add_argument_group("lock")
    g.add_argument("--stamp-repo", default="~/research/drafts/stamp"); g.add_argument("--commit", default="")
    g.add_argument("--n-notes", type=int, default=300); g.add_argument("--max-p2c", type=int, default=20)
    g.add_argument("--max-cases-per-patient", type=int, default=1); g.add_argument("--irrelevant-mode", choices=("swap", "filler"), default="swap")
    g.add_argument("--cap", type=int, default=16384); g.add_argument("--n-samples", type=int, default=4)
    g.add_argument("--retrain-retriever", type=lambda s: s.lower() in ("1", "true", "yes"), default=True)
    g.add_argument("--b-source", choices=("sibling", "excludes1"), default="excludes1")
    g.add_argument("--tabular", default="data/icd10cm/icd10cm-tabular-2026.xml"); g.add_argument("--curated-pairs", default="")
    g.add_argument("--max-partners", type=int, default=10)
    a = ap.parse_args()
    if a.stage == "lock":
        if not a.commit:
            sys.exit("lock: --commit <sha of the §1b commit in the stamp repo> is required")
        return stage_lock(a)
    lock = read_lock(a.dry_run)
    print(f"LOCK: {json.dumps({k: lock.get(k) for k in LOCK_KEYS + ('commit',)})}")
    return {"draw": stage_draw, "retriever": stage_retriever, "shortlist": stage_shortlist, "screen": stage_screen,
            "cases": stage_cases, "authored": stage_authored, "freeze": stage_freeze}[a.stage](a, lock)


if __name__ == "__main__":
    main()
