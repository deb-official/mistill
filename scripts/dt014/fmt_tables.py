"""DT-014: render the plan's read-out tables (PLAN/DT-014-R2-RUNS.md §A.1, §A.3, §B.1, §D.1) from the pipeline's JSONs,
so no number in the plan is typed by hand. Aggregates only.

    python scripts/dt014/fmt_tables.py audit  --json audit_SmolLM3-3B.json audit_Qwen3-4B.json
    python scripts/dt014/fmt_tables.py eps    --json A_PREVIEW.json
    python scripts/dt014/fmt_tables.py cfg    --json cfg_check.json --runs <run> ...
"""
import argparse
import json


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "–"


def audit(paths):
    out = ["| Student (events) | Phase | Teacher rows | Legacy groups (rows in them; notes) | Teacher rows never used, legacy | "
           "Student rows legacy / near-miss | Student rows compared with another contrast's target, legacy | Same, near-miss | "
           "Teacher rows used legacy / near-miss | Near-miss repeats (teacher / student) |", "|" + "---|" * 10]
    extra = []
    for p in paths:
        d = json.load(open(p))
        st, em = d["meta"]["student"], d["meta"]["event_mode"]
        for ph in ("P1", "P2"):
            v = d["phases"][ph]
            lg, nm = v["legacy"], v["nearmiss"]
            out.append(f"| {st} ({em}) | {ph} | {v['teacher_rows']:,} | {v['legacy_groups']:,} ({v['legacy_rows_in_groups']:,}; "
                       f"{v['notes_with_a_group']}/{d['n_notes']}) | {v['teacher_rows_never_usable_legacy']:,} "
                       f"({pct(v['teacher_rows_never_usable_legacy'], v['teacher_rows'])}) | {lg['student_rows']:,} / {nm['student_rows']:,} | "
                       f"{lg['mistargeted_student_rows']:,} ({pct(lg['mistargeted_student_rows'], lg['student_rows'])}; "
                       f"{lg['notes_with_mistargeted']} notes) | {nm['mistargeted_student_rows']:,} | "
                       f"{lg['teacher_rows_used']:,} / {nm['teacher_rows_used']:,} | {v['nearmiss_teacher_repeats']} / {nm['student_repeats']} |")
        v = d["phases"]["P2"]
        h = v["legacy_group_size_hist"]
        sizes = sorted(int(k) for k in h)
        if sizes:
            extra.append(f"- {st}: legacy group sizes (P2) {sizes[0]}–{sizes[-1]}; size 2: {h[str(sizes[0])]:,} groups, "
                         f"size ≥ 5: {sum(n for k, n in h.items() if int(k) >= 5):,}. A dropped row vs the row that replaced it: "
                         f"|Δc| median {v['dropped_vs_used_abs_dc']['median']:.3f}, mean {v['dropped_vs_used_abs_dc']['mean']:.3f}, "
                         f"p90 {v['dropped_vs_used_abs_dc']['p90']:.3f}; attention KL median {v['dropped_vs_used_kl']['median']:.4f}, "
                         f"mean {v['dropped_vs_used_kl']['mean']:.4f}, p90 {v['dropped_vs_used_kl']['p90']:.4f} "
                         f"(n {v['dropped_vs_used_kl']['n']:,}).")
        if "cross_tokenizer" in d:
            c = d["cross_tokenizer"]
            extra.append(f"- {st} (cross-tokenizer ids): stored events matched to an own event {c['events_legacy']:,} (legacy) / "
                         f"{c['events_nearmiss']:,} (near-miss); own competitor ids that change under the fix "
                         f"{c['competitor_changed']:,}; events dropped by the near-miss match (no own near-miss overlaps) "
                         f"{c['dropped_by_nearmiss']:,}. Teacher P2 rows with no student row under either key: "
                         f"{v['teacher_rows_unused_nearmiss']:,} of {v['teacher_rows']:,} "
                         f"({pct(v['teacher_rows_unused_nearmiss'], v['teacher_rows'])}).")
    return "\n".join(out + [""] + extra)


def eps(path):
    d = json.load(open(path))
    out = ["| Student | ε_own P2C k40 (pair) | ε_own P2C k8 | ε_task (per-note F1) | Existing gains over bf16 CoT-KD, P2C k40 (s0 / s1 / s2) | "
           "Original s0 − bf16 CoT-KD s0, task [95%] | PC-T − original s0, P2C k40 [95%] |", "|" + "---|" * 7]
    for st, v in d["students"].items():
        def e(q):
            pr = v[q]["pairs"]; k = max(pr, key=lambda x: abs(pr[x]))
            return f"{v[q]['eps']:.4f} ({k})"
        g = v["existing_gains_P2C_k40"]; ni = v["original_noninferior"]
        pc = v.get("pct_minus_original_P2C_k40")
        pcs = (f"{pc['point']:+.4f} [{pc['lo']:+.4f}, {pc['hi']:+.4f}]; {pc['higher']} higher / {pc['lower']} lower of {pc['notes']}"
               if pc else "– (no legacy rerun at the current code)")
        out.append(f"| {st} | {e('eps_own_P2C_k40')} | {e('eps_own_P2C_k8')} | {e('eps_task')} | "
                   f"{g['s0']:+.3f} / {g['s1']:+.3f} / {g['s2']:+.3f} | {ni['point']:+.4f} [{ni['lo']:+.4f}, {ni['hi']:+.4f}] | {pcs} |")
    return "\n".join(out)


KEYS = ("arm", "bf16_params", "lambda_p1", "lambda_p2", "terms", "write_norm", "k", "kl_mode", "yarn_factor", "thinking",
        "n_examples", "lr", "epochs", "global_batch", "beta", "d2_beta")


def cfg(path, runs):
    rows = {r["run"]: r for r in json.load(open(path))}
    cols = [k for k in KEYS if any(k in rows.get(r, {}) for r in runs)]
    out = ["| Run | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in runs:
        x = rows.get(r)
        if x is None or "error" in x:
            out.append(f"| {r} | " + " | ".join(["(config not on AICR)"] + [""] * (len(cols) - 1)) + " |")
            continue
        out.append(f"| {r} | " + " | ".join(str(x.get(k, "–")) for k in cols) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["audit", "eps", "cfg"])
    ap.add_argument("--json", nargs="+", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    print(audit(a.json) if a.what == "audit" else eps(a.json[0]) if a.what == "eps" else cfg(a.json[0], a.runs))
