#!/usr/bin/env python3
"""DT-004 Stage 5 (memo B2 §1b §4, implementation gates): write / verify `DT-004/ARTIFACTS.lock.json` BEFORE any training or reserved
evaluation output. It pins, by full SHA-256: the rankings (HD-MQ, HD-MQ-base final-line contrast files + their contrast / knock-in reads),
the two student pools (DT-004/pools), the targets (an aggregate digest over every target file: sorted (name, sha256) pairs, plus counts and
the builder's metadata), the Stage-5 trace sets (aggregate digests), LOCK.json and the EF-MQ FROZEN.txt, and every training, evaluation
and reader script (the task-gate and paired-correctness readers included). Only CAUSAL_SETS.lock.json (Stage 7) stays pending. `--verify`
recomputes every digest. Standard library only.

  python scripts/dt004/dt004_artifacts_lock.py --durable $D [--verify]
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = ["scripts/train_student.py", "scripts/eval_student.py", "scripts/eval_mechanism.py", "scripts/vllm_generate.py", "scripts/precompute_targets.py",
        "scripts/attribute_heads.py", "scripts/read_attribution.py", "scripts/knockin_bins.py", "scripts/read_knockin.py", "scripts/select_lambda.py",
        "scripts/m4_paired.py", "scripts/rebuttal/read_ef.py", "scripts/rebuttal/ef_common.py", "scripts/rebuttal/ef_draws.py",
        "scripts/rebuttal/ef_generate.py", "scripts/rebuttal/ef_intervene_generate.py", "scripts/rebuttal/ef_claims.py",
        "scripts/dt004/dt004_stats.py", "scripts/dt004/task_gate_read.py", "scripts/dt004/gp_read.py", "scripts/dt004/dt004_pools.py",
        "scripts/dt004/dt004_traces.sbatch", "scripts/dt004/dt004_rank.sbatch", "scripts/dt004/dt004_targets.sbatch", "scripts/dt004/dt004_artifacts_lock.py",
        "scripts/dt004/dt004_train.sbatch", "scripts/dt004/mech_no_events.py", "tests/test_dt004_corpus.py",
        "src/mistill/tasks/musique.py", "src/mistill/mech.py", "src/mistill/targets.py", "src/mistill/metrics.py",
        "tests/test_dt004_readers.py", "tests/test_dt004_lock_rules.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree(d):
    """Aggregate digest of a directory: sha256 over the sorted 'relpath\\tsha256' lines of every file."""
    d = Path(d); files = sorted(p for p in d.rglob("*") if p.is_file())
    lines = [f"{p.relative_to(d)}\t{sha(p)}" for p in files]
    return {"n_files": len(files), "bytes": sum(p.stat().st_size for p in files), "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}


def build(D):
    A = D / "artifacts"
    ranks = {}
    for h in ("HD-MQ", "HD-MQ-base"):
        for f in ("head_sets_contrast_final.json", "CONTRAST_final.log", "KNOCKIN_final.log"):
            ranks[f"{h}/{f}"] = sha(A / h / f)
    tg = {}
    for t in ("targets_mq", "targets_mq_mech"):
        tg[t] = tree(A / "DT-004" / t)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {
        "artifacts_lock": {"campaign": "DT-004", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code_commit": commit,
                           "references": {"DT-004/LOCK.json": sha(A / "DT-004/LOCK.json"), "REBUTTAL/B2/ef_mq/FROZEN.txt": sha(A / "REBUTTAL/B2/ef_mq/FROZEN.txt")},
                           "note": "the implementation manifest of memo B2 §1b (implementation gates); it does not change §1b"},
        "rankings": ranks,
        "pools": {f"DT-004/pools/{n}.json": sha(A / "DT-004/pools" / f"{n}.json") for n in ("mistill_hd", "randheads_pool0")},
        "targets": tg,
        "files": {f"DT-004/targets_mq_mech/{n}": sha(A / "DT-004/targets_mq_mech" / n) for n in ("no_events.json", "mech_config.json")},
        "traces": {t: tree(A / t) for t in ("TR-011-train2k", "TR-011-rank", "TR-011-val", "TR-011-pairs-orig")},
        "code_sha256": {f: sha(REPO / f) for f in CODE},
        "pending": {"CAUSAL_SETS.lock.json": "Stage 7, before any EF-MQ causal output"},
    }


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--durable", required=True); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(); D = Path(a.durable); out = D / "artifacts/DT-004/ARTIFACTS.lock.json"
    if a.verify:
        old = json.loads(out.read_text()); new = build(D); bad = []
        for sec in ("rankings", "pools", "targets", "files", "traces", "code_sha256"):
            for k, v in old.get(sec, {}).items():
                if new[sec].get(k) != v:
                    bad.append(f"{sec}:{k}")
        for k, v in old["artifacts_lock"]["references"].items():
            if new["artifacts_lock"]["references"][k] != v:
                bad.append(f"ref:{k}")
        print("VERIFY", "OK" if not bad else "MISMATCH", bad); return 0 if not bad else 1
    if out.exists():
        sys.exit(f"{out} exists; use --verify")
    lock = build(D); out.write_text(json.dumps(lock, indent=1))
    print(f"wrote {out}: targets {lock['targets']['targets_mq']['n_files']} logit / {lock['targets']['targets_mq_mech']['n_files']} mech files; "
          f"{len(lock['code_sha256'])} code files; code {lock['artifacts_lock']['code_commit'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
