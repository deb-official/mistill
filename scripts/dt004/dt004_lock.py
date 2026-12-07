#!/usr/bin/env python3
"""DT-004 Stage 4: write / verify `DT-004/LOCK.json`, the machine-readable companion of memo B2 §1b and memo B1 §1b (paper repo, tag
`dt004-lock`). It records full SHA-256 digests of every fixed input and every named script at the code commit, the derived id lists
(the 2,000 training ids, the `mq_rank` group map, the 385 two-hop `mq_pairs` screening bases), the locked decisions, and the readers
still to be built as PENDING (no hash claimed; they are pinned in `ARTIFACTS.lock.json` before training or reserved evaluation output).
Writes `<durable>/artifacts/DT-004/LOCK.json` and `mq_rank_groups.json`; `--verify` recomputes every digest and list and reports
mismatches. Standard library only.

  python scripts/dt004/dt004_lock.py --durable $D --stamp-commit <sha> --b2-1b-sha <sha> --b1-1b-sha <sha> [--verify]
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_FILES = ["src/mistill/tasks/musique.py", "src/mistill/tasks/base.py", "src/mistill/metrics.py", "src/mistill/mech.py",
              "scripts/select_lambda.py", "scripts/m4_paired.py", "scripts/read_attribution.py", "scripts/knockin_bins.py",
              "scripts/read_knockin.py", "scripts/attribute_heads.py", "scripts/precompute_targets.py", "scripts/train_student.py",
              "scripts/eval_student.py", "scripts/eval_mechanism.py", "scripts/vllm_generate.py",
              "scripts/rebuttal/read_ef.py", "scripts/rebuttal/ef_common.py", "scripts/rebuttal/ef_draws.py", "scripts/rebuttal/ef_generate.py",
              "scripts/rebuttal/ef_intervene_generate.py", "scripts/rebuttal/ef_claims.py", "scripts/dt004/ef_mq_build_pairs.py",
              "scripts/dt004/build_musique_sets.py", "scripts/dt004/tieband_read.py", "scripts/dt004/dt004_lock.py",
              "PLAN/DT-004-ADAPTER-SPEC.md", "tests/test_dt004_lock_rules.py"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_list(xs):
    return hashlib.sha256("\n".join(xs).encode()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def build(a):
    D = Path(a.durable); mq = D / "data/musique"; s1 = mq / "split_v1"
    sums = {}
    for l in (s1 / "SHA256SUMS").read_text().splitlines():
        h, f = l.split(None, 1); sums[f.strip()] = h
    order = json.loads((mq / "split_v1_orders/mq_train_order_v2.json").read_text())
    dev = set(order["dev_v1"]) | set(order["dev_v2"])
    train_ids = [x for x in order["order"] if x not in dev][:2000]
    ex_train = {r["id"] if "id" in r else r.get("example_id"): r for r in jl(s1 / "mq_train/examples.jsonl")}
    grp = lambda r: r.get("group_id")
    train_groups = sorted({grp(ex_train[x]) for x in train_ids})
    rank = jl(s1 / "mq_rank/examples.jsonl"); rank_map = {(r.get("id") or r.get("example_id")): grp(r) for r in rank}
    pairs2 = [(r.get("id") or r.get("example_id")) for r in jl(s1 / "mq_pairs/examples.jsonl") if r.get("n_hops") == 2]
    ids = lambda s: [l.strip() for l in (s1 / s / "ids.txt").read_text().splitlines() if l.strip()]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lock = {
        "lock": {"campaign": "DT-004", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "paper_repo": "the paper repository",
                 "paper_tag": "dt004-lock", "paper_commit": a.stamp_commit,
                 "memo_1b_sha256": {"reviews/results/B2-musique.md §1b": a.b2_1b_sha, "reviews/results/B1-clinical-boundary.md §1b": a.b1_1b_sha},
                 "calibration_band_commits": {"B2 §1.1a 2026-10-23": "28014bb0db28523d0e48c3011ea24e13843112c5",
                                              "B2 §1.1a 2026-10-24 amendment": "a866a53b6da2a2a8d9ba82f63de4abc4d45d987d",
                                              "B1 §1.1a 2026-10-23": "9495e81b0b2a815516739928a593bdb6499c8abb"},
                 "code_repo": "this repository", "code_commit": commit, "adapter_commit": "d4b5ce8c3034852f5c47412f3defc297da81cabe"},
        "fixed_inputs": {"split_v1/SHA256SUMS": sha_file(s1 / "SHA256SUMS"), "split_v1/split_manifest.json": sha_file(s1 / "split_manifest.json"),
                         "split_v1 files (SHA256SUMS)": sums, "split_v1_orders/mq_train_order_v2.json": sha_file(mq / "split_v1_orders/mq_train_order_v2.json"),
                         "HD-MQ-dev2/head_sets_contrast_final.json (development calibration set)": sha_file(D / "artifacts/HD-MQ-dev2/head_sets_contrast_final.json"),
                         "REBUTTAL/B2/ef_mq_dev2/approval_ledger.csv (pilot, U3)": sha_file(D / "artifacts/REBUTTAL/B2/ef_mq_dev2/approval_ledger.csv")},
        "sets": {"mq_train_ids": {"n": len(train_ids), "n_groups": len(train_groups), "rule": "order_v2['order'] minus dev_v1 and dev_v2, first 2000",
                                  "sha256": sha_list(train_ids), "ids": train_ids},
                 "mq_rank": {"n": len(rank_map), "n_groups": len(set(rank_map.values())), "ids_sha256": sha_list(ids("mq_rank")), "group_map_file": "DT-004/mq_rank_groups.json",
                             "group_map_sha256": hashlib.sha256(json.dumps(rank_map, sort_keys=True).encode()).hexdigest()},
                 "mq_val": {"n": len(ids("mq_val")), "ids_sha256": sha_list(ids("mq_val"))},
                 "mq_eval": {"n": len(ids("mq_eval")), "ids_sha256": sha_list(ids("mq_eval"))},
                 "ef_mq_screening": {"n": len(pairs2), "rule": "mq_pairs examples in frozen order with n_hops == 2", "sha256": sha_list(pairs2), "ids": pairs2}},
        "code_sha256": {f: sha_file(REPO / f) for f in CODE_FILES},
        "decisions": {
            "scope": "answer-event-only adaptation (L1 a); final-line P2 primary; P2C exploratory under the exclusive-alternative convention (L2); trace sites diagnostics only (L3)",
            "decoding": {"thinking": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 16384, "yarn_factor": 1.0},
            "arms": {"cotkd": "Qwen3-4B__vanilla_mq__s{0,1,2}", "mistill": "Qwen3-4B__mech_mq_l<λ>__s0 -> s1,s2 at the pick",
                     "randheads": "Qwen3-4B__mech_mq_randheads_pool0_l<λ>__s0 -> s1,s2 at its pick", "pools": 1, "pool_seed": 0},
            "lambda_grid": [0.03, 0.1, 0.3], "lambda_outward": {"below": 0.01, "above": 1.0, "max_added_cells_per_family": 1},
            "recipe": {"lr": 1e-5, "global_batch": 8, "warmup": 0.05, "epochs": 2, "weight_decay": 0.0, "terms": "attn,inter", "write_norm": "znote", "k": 40,
                       "loss_phases": ["P2"], "precision": "bf16 (A2)"},
            "selection": {"set": "mq_val (1203)", "metric": "answer_f1", "valid_floor": 0.95, "tie_band": 0.017, "tie_rule": "smallest lambda within the band",
                          "no_eligible": "selection failure", "tool": "select_lambda.py --task musique --tie-rule smaller --tie 0.017 --valid-floor 0.95"},
            "seeds": {"training": "train_student --seed s, s in {0,1,2}", "native_qa_generation": "seed = 0 + question index in its split manifest (vllm_generate)",
                      "pair_generation": "seed = 0 + 1000 * case_index + sample (ef_common.sample_seed); shared across conditions and arms",
                      "random_head_draws": "protocol 2: int.from_bytes(sha256('<set>:randheads:<d>'.encode()).digest()[:8], 'little'), d = 0,1,2; layer/count-matched, excluding selected heads, distinct within a draw",
                      "knockin_random_sets": "default_rng(int.from_bytes(question_id.encode()[-4:], 'little') + 1)", "bootstrap": {"seed": 0, "draws": 10000}},
            "primary_sequence": [
                {"step": 1, "family": "recovery", "contrast": "MISTILL(pick) - CoT-KD", "estimand": "own-heads final-line P2 recovery at k=40, common support per seed pair, per-question mean over seed pairs", "criterion": "lower 95% bound > 0",
                 "reader": "m4_paired.py --kind P2 --k 40 --cfg global --min-range 1.0 --cluster-notes --group-map DT-004/mq_rank_groups.json"},
                {"step": 2, "family": "task gate", "contrast": "MISTILL(pick) - CoT-KD", "estimand": "official answer macro-F1 on mq_eval (1610), paired per question, three seeds", "criterion": "lower 95% bound > -0.02 (tolerated loss)", "reader": "PENDING"},
                {"step": 3, "family": "behaviour", "contrast": "MISTILL(pick) - CoT-KD", "estimand": "G_P,clean on EF-MQ, three seeds, vLLM, N=4", "criterion": "lower 95% bound > 0", "reader": "PENDING"},
                {"step": 4, "family": "causal route", "rule": "teacher gate first (prefill-inclusive mask; HD-MQ final-line P2 top-40; §1.1a bands; clean P >= 0.30; NOT CALIBRATED over INCONCLUSIVE; NONSPECIFIC on collapse); student causal runs only if CALIBRATED; student heads = own HD-S final-line P2 top-40 frozen in CAUSAL_SETS.lock.json"}],
            "hierarchy": "fixed sequence; a later step is confirmatory only if every earlier step passes, otherwise descriptive",
            "intervals": "95% percentile bootstrap over base-question groups, 10000 draws, seed 0; matched arms and seed pairs resampled together",
            "magnitude_bounds": {"recovery": 0.03, "behaviour_P": 0.10, "wording": "bounded within ±bound; never 'no transfer' or zero effect; not applied to L_P"},
            "precision": "attained n, groups, intervals and assumption-dependent precision reported (memo B2 §3.9)",
            "pairs": "L7 a conventions (memo B2 §1b §13); original-only eligibility traces are the declared pre-freeze exception; FROZEN.txt before any EF-MQ evaluation output",
            "b1": "prefill-inclusive operator NOT CALIBRATED (both readings retained; precedence resolved after the read); decode INCONCLUSIVE; no student claim; bf16 pair not run; EF-conf follow-up not triggered"},
        "pending": {"task_gate_reader": "PENDING", "paired_correctness_reader": "PENDING", "read_dt004.sh": "PENDING",
                    "ARTIFACTS.lock.json": "PENDING (Stage 5: HD-MQ, HD-MQ-base, pool 0, targets; pins the readers before training or reserved evaluation output)",
                    "CAUSAL_SETS.lock.json": "PENDING (Stage 7, before any EF-MQ causal output)", "FROZEN.txt": "PENDING (EF-MQ cohort freeze)"},
    }
    return lock, rank_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--durable", required=True); ap.add_argument("--stamp-commit", required=True)
    ap.add_argument("--b2-1b-sha", required=True); ap.add_argument("--b1-1b-sha", required=True); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out = Path(a.durable) / "artifacts/DT-004"; lp = out / "LOCK.json"
    lock, rank_map = build(a)
    if a.verify:
        old = json.loads(lp.read_text()); bad = []
        def cmp(x, y, path=""):
            if isinstance(x, dict):
                for k in x:
                    if path in ("", "lock") and k == "created_at":
                        continue
                    cmp(x[k], (y or {}).get(k), f"{path}.{k}" if path else k)
            elif x != y:
                bad.append(path)
        cmp(old, lock)
        g = json.loads((out / "mq_rank_groups.json").read_text())
        if hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest() != lock["sets"]["mq_rank"]["group_map_sha256"]:
            bad.append("mq_rank_groups.json")
        sums_ok = all(sha_file(Path(a.durable) / "data/musique/split_v1" / f) == h for f, h in lock["fixed_inputs"]["split_v1 files (SHA256SUMS)"].items())
        if not sums_ok:
            bad.append("split_v1 file contents vs SHA256SUMS")
        print("VERIFY", "OK" if not bad else "MISMATCH", bad); return 0 if not bad else 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "mq_rank_groups.json").write_text(json.dumps(rank_map, sort_keys=True, indent=1))
    lp.write_text(json.dumps(lock, indent=1))
    s = lock["sets"]
    print(f"wrote {lp}: train {s['mq_train_ids']['n']} ids / {s['mq_train_ids']['n_groups']} groups; mq_rank {s['mq_rank']['n']} / {s['mq_rank']['n_groups']} groups; "
          f"mq_val {s['mq_val']['n']}; mq_eval {s['mq_eval']['n']}; EF-MQ screening {s['ef_mq_screening']['n']}; {len(lock['code_sha256'])} code files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
