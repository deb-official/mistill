#!/usr/bin/env python3
r"""The paper's numbers for the ICML round-3 Phase-1 runs A-E. Called by paper_numbers_icml.run() last; never run on its own.

No statistic is computed here. Every number is a field of a stored, locked reader output:
  DT-014/A_RESULT.json   scripts/dt014/read_a.py (LOCK_A_READ)   the target-key fix, one corrected seed per student
  DT-014/B_RESULT.json   scripts/dt014/read_b.py (LOCK_B_READ)   fp32 SmolLM3-3B lambda re-selection (post hoc), seed 0
  DT-014/B_SELECTION.json scripts/dt014/select_b.py (LOCK_B_SEL)  its validation selection
  DT-014/D_RESULT.json   scripts/dt014/read_d.py (LOCK_D_READ)   OPD and DistiLLM-2 own-heads chains, Qwen3-4B
  DT-015/C_RESULT.json   scripts/dt015/read_c.py (READLOCK_C 523410a8...)  the decision-token placebo, bf16 SmolLM3-3B
  DT-015/E_RESULT.json   scripts/dt015/read_e.py (READLOCK_E 58749dfe...)  the measurement re-reads of Table 1 (HD-001)
The DT-014 directory is $MISTILL_DT014 if set (the AICR run reads /scratch/saharoy_d_neu/dt014/tree/artifacts/DT-014), else
<artifacts>/DT-014. The sha256 of every input is logged.

Macro families:
  \NIcKey<Smol|Qwen>...    A: Own / Task / OwnKEight / PTwo (corrected - original seed 0, Mean Lo Hi), EpsOwn / EpsTask / EpsOwnKEight
                           (seed spread), Moved / TaskMoved (reading), NiLo / NiOrigLo (non-inferiority lower bounds), Qwen Ctl...
                           (corrected - legacy-key control), Smol Pct... (corrected - legacy rerun).
  \NIcLam<lambda>...       B: KForty / KEight / Task (Mean Lo Hi), Valid; Pick, Outcome; ValGain / ValFone per lambda.
  \NIcPla...               C: Pre (MISTILL - CoT-KD), Att (attention-only - CoT-KD), Pla (placebo - CoT-KD), shares, pairs, AttMis...,
                           Task..., Valid..., Reuse.
  \NIcBase<Opd|Dtwo>...    D: <cell><contrast> with cell PTwoCKForty / PTwoCKEight / PTwoKForty and contrast XCot / MisX / XBase.
  \NIcE...                 E: Table 1 cells (tab_faith_icml.tex), the full re-read (tab_e_full.tex), readings and overlaps.

Checks (the run fails rather than print numbers beside a sentence they contradict): every reading is re-derived from the stored
fields by its plan's rule and must equal the stored label and the label the paper's prose was written for (EXPECT_* below).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

N_T = 150
STOK = {"SmolLM3-3B": "Smol", "Qwen3-4B": "Qwen"}
KTOK = {"P1": "POne", "P2": "PTwo", "P2C": "PTwoC"}
KNUM = {"3": "Three", "8": "Eight", "40": "Forty", "100": "OneHundred"}
LTOK = {"0.001": "PtZeroZeroOne", "0.003": "PtZeroZeroThree", "0.01": "PtZeroOne", "0.03": "PtZeroThree", "0.1": "PtOne"}
SETTOK = {"global": "Global", "random": "Random", "lmrandom": "LmRandom", "bottom": "Bottom", "global_tn": "GlobalTn",
          "bottom_tn": "BottomTn"}
NONINF = -0.02
# the readings the prose states (read 2026-12-20 / 2026-12-21; checked, never assumed)
EXPECT_A = {"SmolLM3-3B": dict(own="NOT_MOVED", task="NOT_MOVED", k8="NOT_MOVED"),
            "Qwen3-4B": dict(own="NOT_MOVED", task="NOT_MOVED", k8="MOVED_DOWN", own_ctl="NOT_MOVED", task_ctl="NOT_MOVED")}
EXPECT_B = dict(pick="0.1", outcome="EDGE", pick_noninf=False)
EXPECT_C = dict(primary="decision tokens matter", att_in_mis="not needed", pla_in_mis="supported")
EXPECT_D = {"opd": "NONE", "distillm2": "NONE"}
EXPECT_E = dict(
    i_bottom={"P1": "large-set ablation not selective", "P2": "large-set ablation not selective"},
    i_global={k: "global necessity stands" for k in KTOK},
    ii={k: "special beyond their layers" for k in KTOK},
    iii={"P1": ("sets stable", False, "pools stand"), "P2": ("partial", True, "pool caveat"), "P2C": ("sets change", True, "pool caveat")},
    iv_robust={k: False for k in KTOK}, iv_flips_stand={k: False for k in KTOK})
SEED_TOK = ("SZero", "SOne", "STwo")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_r3(pn, A: Path, T: dict, fail):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, fpct = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.fpct
    D14 = Path(os.environ.get("MISTILL_DT014", str(A / "DT-014")))

    def load(p: Path):
        j = pn.jload(p)
        if j is None:
            fail(f"R3: {p} absent or unreadable")
        LOG(f"R3 input {p} sha256 {sha(p)}")
        return j

    def iv(toks, d, sec, src, stat, dec=3):
        """Mean Lo Hi of a {point, lo, hi} | {mean, ci95} | {delta, ci95} record."""
        if "point" in d:
            v, lo, hi = d["point"], d["lo"], d["hi"]
        else:
            v, (lo, hi) = d.get("mean", d.get("delta")), d["ci95"]
        R.add(toks + ("Mean",), v, fsgn(v, dec), stat=stat, src=src, section=sec)
        R.add(toks + ("Lo",), lo, fsgn(lo, dec), stat=stat + " (95% lower)", src=src, section=sec)
        R.add(toks + ("Hi",), hi, fsgn(hi, dec), stat=stat + " (95% upper)", src=src, section=sec)
        for k, t in (("higher", "Higher"), ("lower", "Lower")):
            if k in d:
                R.add(toks + (t,), d[k], fint(d[k]), stat=stat + f", notes {k}", src=src, section=sec)
        return v, lo, hi

    def moved(d, eps):
        lo, hi, pt = d["lo"], d["hi"], d["point"]
        if (lo > 0 or hi < 0) and abs(pt) > eps:
            return "MOVED_UP" if pt > 0 else "MOVED_DOWN"
        return "NOT_MOVED"

    n0 = len(R.order)
    # ============================================================ A: the target-key fix
    sec = ("ICML R3, run A (DT-014): the target-key collision fixed, one corrected seed per student, corrected - original seed 0; "
           "DT-014/A_RESULT.json (scripts/dt014/read_a.py, PLAN/DT-014-R2-RUNS.md §A.3)")
    src = "DT-014/A_RESULT.json"
    a = load(D14 / "A_RESULT.json")
    if a.get("preview") or a.get("any_missing"):
        fail("R3 A: preview or missing cells")
    any_moved = False
    for S, st in STOK.items():
        J = a["students"][S]
        e_own, e_task, e_k8 = J["eps_own_P2C_k40"]["eps"], J["eps_task"]["eps"], J["eps_own_P2C_k8"]["eps"]
        for t, d in (("Own", J["D_own_P2C_k40"]), ("OwnKEight", J["secondary"]["D_own_P2C_k8"]),
                     ("PTwo", J["secondary"]["D_own_P2_k40"])):
            if d["notes"] != N_T:
                fail(f"R3 A {S} {t}: {d['notes']} notes")
            iv(("IcKey", st, t), d, sec, src, f"{S} corrected - original s0, own-heads {d['kind']} k{d['k']}, note bootstrap")
        iv(("IcKey", st, "Task"), J["D_task"], sec, src, f"{S} corrected - original s0, per-note F1, paired bootstrap")
        for t, x in (("EpsOwn", e_own), ("EpsTask", e_task), ("EpsOwnKEight", e_k8)):
            R.add(("IcKey", st, t), x, fnum(x, 4), stat="largest |paired mean difference| between two existing MISTILL seeds",
                  src=src, section=sec)
        got = dict(own=moved(J["D_own_P2C_k40"], e_own), task=moved(J["D_task"], e_task),
                   k8=moved(J["secondary"]["D_own_P2C_k8"], e_k8))
        if got["own"] != J["outcome_own" if S == "SmolLM3-3B" else "outcome_own_uncontrolled"] or \
                got["task"] != J["outcome_task" if S == "SmolLM3-3B" else "outcome_task_uncontrolled"] or \
                got["k8"] != J["secondary"]["outcome_k8"]:
            fail(f"R3 A {S}: re-derived {got} disagrees with the stored outcomes")
        if S == "Qwen3-4B":
            c = J["control"]
            iv(("IcKey", st, "CtlOwn"), c["D_own_vs_control"], sec, src, "Qwen3-4B corrected - legacy-key control, own-heads P2C k40")
            iv(("IcKey", st, "CtlTask"), c["D_task_vs_control"], sec, src, "Qwen3-4B corrected - legacy-key control, per-note F1")
            iv(("IcKey", st, "CtlOrigOwn"), c["control_minus_original_own"], sec, src, "Qwen3-4B control - original s0, own-heads P2C k40")
            got["own_ctl"] = moved(c["D_own_vs_control"], e_own)
            got["task_ctl"] = moved(c["D_task_vs_control"], e_task)
            if (got["own_ctl"], got["task_ctl"]) != (c["outcome_own_vs_control"], c["outcome_task_vs_control"]):
                fail("R3 A Qwen3-4B: control outcomes disagree")
            # amendment 1: a Qwen move counts only if it holds against both the original and the control
            final_own = got["own"] if got["own"] == got["own_ctl"] else "NOT_MOVED"
            final_task = got["task"] if got["task"] == got["task_ctl"] else "NOT_MOVED"
            if (final_own, final_task) != (J["outcome_own"], J["outcome_task"]):
                fail("R3 A Qwen3-4B: controlled outcomes disagree")
        else:
            iv(("IcKey", st, "Pct"), J["secondary"]["corrected_minus_pct_P2C_k40"], sec, src,
               "SmolLM3-3B corrected - legacy-key rerun (PC-T), own-heads P2C k40")
            final_own, final_task = got["own"], got["task"]
        for k, v in EXPECT_A[S].items():
            if got[k] != v:
                fail(f"R3 A {S} {k}: re-derived {got[k]!r}, the prose expects {v!r}")
        any_moved |= final_own != "NOT_MOVED" or final_task != "NOT_MOVED"
        ni, ni0 = J["secondary"]["corrected_noninferior"], J["original_noninferior"]
        if ni["noninferior_m0.02"] != (ni["lo"] > NONINF):
            fail(f"R3 A {S}: corrected non-inferiority flag disagrees with its bound")
        R.add(("IcKey", st, "NiLo"), ni["lo"], fsgn(ni["lo"], 3), stat="corrected s0 - bf16 CoT-KD s0, per-note F1, 95% lower",
              src=src, section=sec)
        R.add(("IcKey", st, "NiOrigLo"), ni0["lo"], fsgn(ni0["lo"], 3), stat="original s0 - bf16 CoT-KD s0, per-note F1, 95% lower",
              src=src, section=sec)
        R.add(("IcKey", st, "GainCorr"), J["secondary"]["corrected_gain_P2C_k40"], fsgn(J["secondary"]["corrected_gain_P2C_k40"]),
              stat="corrected s0 - bf16 CoT-KD s0, own-heads P2C k40 (descriptive)", src=src, section=sec)
        gs = J["existing_gains_P2C_k40"]
        R.add(("IcKey", st, "GainMin"), min(gs.values()), fsgn(min(gs.values())), stat="existing seeds' gains, smallest", src=src, section=sec)
        R.add(("IcKey", st, "GainMax"), max(gs.values()), fsgn(max(gs.values())), stat="existing seeds' gains, largest", src=src, section=sec)
    if any_moved or a["A_MOVES"]:
        fail("R3 A: the prose is written for A_MOVES = false")

    # ============================================================ B: fp32 SmolLM3-3B lambda re-selection (post hoc)
    sec = ("ICML R3, run B (DT-014): fp32 SmolLM3-3B lambda re-selected for own-heads recovery under the task margin, post hoc, seed 0; "
           "DT-014/B_RESULT.json, B_SELECTION.json")
    src = "DT-014/B_RESULT.json"
    b = load(D14 / "B_RESULT.json")
    bs = load(D14 / "B_SELECTION.json")
    if not (b["pick"] == bs["pick"] == EXPECT_B["pick"]):
        fail(f"R3 B: pick {b['pick']} / selection {bs['pick']}, the prose expects {EXPECT_B['pick']}")
    grid = sorted((r["lambda"] for r in bs["rows"]), key=float)
    outcome = "EDGE" if b["pick"] == grid[-1] else None
    if not (outcome == b["outcome"] == bs["pick_position"].upper() == EXPECT_B["outcome"]):
        fail(f"R3 B: outcome {b['outcome']}, position {bs['pick_position']}")
    for lam, c in b["curve_seed0_test"].items():
        lt = LTOK[lam]
        for t, k in (("KForty", "P2C_k40"), ("KEight", "P2C_k8")):
            if c[k]["notes"] != N_T:
                fail(f"R3 B {lam} {k}: {c[k]['notes']} notes")
            iv(("IcLam", lt, t), c[k], sec, src, f"fp32 MISTILL l{lam} s0 - fp32 CoT-KD s0, own-heads {k}, note bootstrap")
        iv(("IcLam", lt, "Task"), c["task"], sec, src, f"fp32 MISTILL l{lam} s0 - fp32 CoT-KD s0, per-note F1, paired bootstrap")
        if c["task"]["noninferior_m0.02"] != (c["task"]["lo"] > NONINF):
            fail(f"R3 B {lam}: non-inferiority flag disagrees with its bound")
        R.add(("IcLam", lt, "Valid"), c["valid_answer_rate"], fnum(c["valid_answer_rate"], 2), stat="valid-answer rate, test",
              src=src, section=sec)
    if b["curve_seed0_test"][b["pick"]]["task"]["noninferior_m0.02"] != EXPECT_B["pick_noninf"]:
        fail("R3 B: the pick's task reading changed")
    for r in bs["rows"]:
        lt = LTOK[r["lambda"]]
        R.add(("IcLam", lt, "ValGain"), r["val_gain_P2C_k40"], fsgn(r["val_gain_P2C_k40"]),
              stat="validation (V2) own-heads P2C k40 gain over CoT-KD s0", src="DT-014/B_SELECTION.json", section=sec)
        R.add(("IcLam", lt, "ValFone"), r["val_micro_f1"], fnum(r["val_micro_f1"]), stat="validation micro-F1",
              src="DT-014/B_SELECTION.json", section=sec)
    R.add(("IcLam", "RefValFone"), bs["reference_val_micro_f1"], fnum(bs["reference_val_micro_f1"]),
          stat="fp32 CoT-KD s0 validation micro-F1", src="DT-014/B_SELECTION.json", section=sec)
    R.add(("IcLam", "Pick"), float(b["pick"]), b["pick"], stat="the re-selected lambda (grid edge)", src=src, section=sec)
    R.add(("IcLam", "GridMax"), float(grid[-1]), grid[-1], stat="the grid's largest lambda", src=src, section=sec)

    # ============================================================ C: the decision-token placebo
    sec = ("ICML R3, run C (DT-015): the decision-token placebo, bf16 SmolLM3-3B, lambda 0.1, three seeds; DT-015/C_RESULT.json "
           "(scripts/dt015/read_c.py, PLAN/DT-015-PLACEBO-R6.md §2.5)")
    src = "DT-015/C_RESULT.json"
    c = load(A / "DT-015/C_RESULT.json")
    if not c["validity"]["met"] or c["validity"]["placebo_match_verdict"] != "PASS":
        fail("R3 C: validity not met")
    pre = c["precondition_mistill_minus_cotkd"]
    pr = c["primary_placebo_in_attention_only"]
    if not pr["denominator"]["met"] or pre["ci95"][0] <= 0:
        fail("R3 C: preconditions not met")
    iv(("IcPla", "Pre"), pre, sec, src, "MISTILL - CoT-KD, own-heads P2C k40, note-clustered over 3 seed pairs")
    iv(("IcPla", "Att"), pr["denominator"]["clustered"], sec, src, "attention-only - CoT-KD, P2C k40, note-clustered")
    iv(("IcPla", "Pla"), pr["numerator"]["clustered"], sec, src, "placebo - CoT-KD, P2C k40, note-clustered")
    iv(("IcPla", "PlaAtt"), pr["matched"], sec, src, "placebo - attention-only, P2C k40, seed-matched, note-clustered")
    sh = pr["share_per_seed"]
    nb = sum(p_["below"] for p_ in pr["all_pairs"])
    if len(pr["all_pairs"]) != 9 or any(p_["notes"] != N_T for p_ in pr["all_pairs"]) or (nb == 9) != pr["below_every"]:
        fail("R3 C: pair counts disagree")
    lab = ("decision tokens matter" if all(x <= 0.30 for x in sh) and nb == 9 else
           "not needed" if pr["share_pooled"] >= 0.80 and nb == 0 else "partial")
    if not (lab == pr["reading"] == EXPECT_C["primary"]):
        fail(f"R3 C: re-derived {lab!r}, stored {pr['reading']!r}")
    for x, t in zip(sh, SEED_TOK):
        R.add(("IcPla", "Share", t), x, fnum(x, 2), stat="placebo share of attention-only's gain, seed", src=src, section=sec)
    R.add(("IcPla", "ShareMax"), max(sh), fnum(max(sh), 2), stat="largest seed share", src=src, section=sec)
    R.add(("IcPla", "SharePooled"), pr["share_pooled"], fnum(pr["share_pooled"], 2), stat="pooled share", src=src, section=sec)
    R.add(("IcPla", "PairsBelow"), nb, str(nb), stat="of 9 placebo-seed x attention-only-seed pairs, below (sign p < 0.05)",
          src=src, section=sec)
    sv = c["secondary_vs_mistill"]
    att = sv["ATT"]
    ash = att["share_per_seed"]
    na = sum(p_["below"] for p_ in att["all_pairs"])
    lab = ("supported" if all(x <= 0.30 for x in ash) and na == 9 else
           "not needed" if att["share_pooled"] >= 0.80 and na == 0 else "partial")
    if not (lab == att["reading"] == EXPECT_C["att_in_mis"]) or sv["PLA"]["reading"] != EXPECT_C["pla_in_mis"]:
        fail(f"R3 C: attention-only in MISTILL re-derived {lab!r}, stored {att['reading']!r}")
    R.add(("IcPla", "AttMisShare"), att["share_pooled"], fnum(att["share_pooled"], 2),
          stat="attention-only's pooled share of MISTILL's gain", src=src, section=sec)
    R.add(("IcPla", "AttMisShareMin"), min(ash), fnum(min(ash), 2), stat="smallest seed share", src=src, section=sec)
    R.add(("IcPla", "AttMisShareMax"), max(ash), fnum(max(ash), 2), stat="largest seed share", src=src, section=sec)
    iv(("IcPla", "AttMis"), att["matched"], sec, src, "attention-only - MISTILL, P2C k40, seed-matched, note-clustered")
    iv(("IcPla", "PlaMis"), sv["PLA"]["matched"], sec, src, "placebo - MISTILL, P2C k40, seed-matched, note-clustered")
    sb = c["beside_seeds_1_2_same_code"]
    if sb["reading"] != EXPECT_C["primary"]:
        fail("R3 C: the same-code seeds read differently")
    R.add(("IcPla", "SameCodeReading"), sb["reading"], sb["reading"], stat="seeds 1-2 only (same code), reading", src=src, section=sec)
    bd = c["beside"]
    for k, t in (("P2C_k8_PLA_minus_REF", "KEightPla"), ("P2C_k8_ATT_minus_REF", "KEightAtt"), ("P2_k40_PLA_minus_REF", "PTwoPla"),
                 ("P2_k40_ATT_minus_REF", "PTwoAtt"), ("task_f1_ATT_minus_REF", "TaskAtt"), ("task_f1_PLA_minus_REF", "TaskPla"),
                 ("task_f1_PLA_minus_ATT", "TaskPlaAtt"), ("task_f1_PLA_minus_MIS", "TaskPlaMis")):
        iv(("IcPla", t), bd[k], sec, src, k + " (beside; decides nothing)")
    va = bd["valid_answer_rate"]
    for arm, t in (("placebo", "Pla"), ("attn", "Att")):
        xs = [v for k, v in va.items() if arm in k]
        R.add(("IcPla", "Valid", t, "Min"), min(xs), fpct(min(xs)), stat=f"{arm} valid-answer rate, lowest seed", src=src, section=sec)
        R.add(("IcPla", "Valid", t, "Max"), max(xs), fpct(max(xs)), stat=f"{arm} valid-answer rate, highest seed", src=src, section=sec)
    R.add(("IcPla", "Reuse"), c["placebo_reuse_share_events"], fpct(c["placebo_reuse_share_events"]),
          stat="share of placebo events on a position reused by another placebo event", src=src, section=sec)
    rows = c["rows_per_pool_att_vs_pla"]
    if rows[0] != rows[1]:
        fail("R3 C: rows per pool differ between attention-only and placebo")

    # ============================================================ D: OPD and DistiLLM-2 own-heads chains
    sec = ("ICML R3, run D (DT-014): own-heads recovery of OPD (bf16) and DistiLLM-2 (fp32) on Qwen3-4B, one seed each, against the "
           "precision-matched CoT-KD and MISTILL (three seeds, note-clustered); DT-014/D_RESULT.json")
    src = "DT-014/D_RESULT.json"
    d = load(D14 / "D_RESULT.json")
    for arm, at in (("opd", "Opd"), ("distillm2", "Dtwo")):
        J = d["arms"][arm]
        k40 = J["P2C_k40"]
        xc, mx = k40["x_minus_cotkd"], k40["mistill_minus_x"]
        if xc["lo"] > 0 and mx["point"] >= -0.02:
            lab = "CARRIES"
        elif xc["lo"] > 0 and mx["lo"] > 0:
            lab = "PARTIAL"
        elif xc["lo"] <= 0:
            lab = "NONE"
        else:
            lab = "MIXED"
        if not (lab == J["reading"] == EXPECT_D[arm]):
            fail(f"R3 D {arm}: re-derived {lab!r}, stored {J['reading']!r}")
        for cell, ct in (("P2C_k40", "PTwoCKForty"), ("P2C_k8", "PTwoCKEight"), ("P2_k40", "PTwoKForty")):
            for k, kt in (("x_minus_cotkd", "XCot"), ("mistill_minus_x", "MisX"), ("x_minus_untrained", "XBase")):
                x = J[cell][k]
                if x["n_notes"] != N_T:
                    fail(f"R3 D {arm} {cell} {k}: {x['n_notes']} notes")
                iv(("IcBase", at, ct, kt), x, sec, src, f"{arm} {cell} {k} ({J['precision']}; MISTILL = {J['mistill']})")

    # ============================================================ E: the measurement re-reads of Table 1
    sec = ("ICML R3, run E (DT-015): Table 1's re-reads on HD-001 -- floored necessity under three ablation references, layer-matched "
           "random sets, the top-letter NULL re-ranking; DT-015/E_RESULT.json (scripts/dt015/read_e.py, PLAN/DT-015-PLACEBO-R6.md §3.4)")
    src = "DT-015/E_RESULT.json"
    e = load(A / "DT-015/E_RESULT.json")
    if not (e["validity_replicate"]["met"] and e["validity_replicate"]["strict"]) or e["notes"] != 100:
        fail("R3 E: validity (STRICT) not met")
    C = e["cells"]

    def cell(kind, k, ref, s, field="nec_floor"):
        key = f"{kind}|{k}|{'ki' if ref == 'ki' else 'nec_' + ref}_{s}"
        x = C.get(key)
        if x is None:
            return None
        x = x["ki" if ref == "ki" else field]
        if x["notes"] != (92 if kind == "P2C" else 100):   # 92 of the 100 notes have a P2C event (Table 1)
            fail(f"R3 E {key}: {x['notes']} notes")
        return x["median"]

    seen = {}

    def reg(kind, k, ref, s, field="nec_floor"):
        if (kind, k, ref, s, field) in seen:
            return seen[(kind, k, ref, s, field)]
        v = cell(kind, k, ref, s, field)
        rt = {"all": "", "trace": "Trace", "res": "Res", "ki": ""}[ref]
        what = {"nec_floor": "Nec", "nec_raw": "NecRaw"}[field] if ref != "ki" else "Ki"
        seen[(kind, k, ref, s, field)] = R.cell(("IcE", KTOK[kind], what + rt, "K" + KNUM[k], SETTOK[s]), v, fnum(v, 2),
                                                stat=f"{kind} k{k} {s} {field if ref != 'ki' else 'knock-in'} ({ref}), median over notes",
                                                src=src, section=sec)
        return seen[(kind, k, ref, s, field)]

    # the readings, re-derived where the stored fields allow
    rd = e["readings"]
    for kind in ("P1", "P2"):
        bt = rd["i_reference"]["bottom_k40"][kind]
        b_tr, b_rs = cell(kind, "40", "trace", "bottom"), cell(kind, "40", "res", "bottom")
        l_tr, l_rs = cell(kind, "40", "trace", "lmrandom"), cell(kind, "40", "res", "lmrandom")
        notsel = b_tr > l_tr + 0.2 and b_rs > l_rs + 0.2
        if not notsel or bt["reading"] != EXPECT_E["i_bottom"][kind]:
            fail(f"R3 E (i) {kind}: bottom-40 reading")
    for kind in KTOK:
        if rd["i_reference"]["global_k8"][kind] != EXPECT_E["i_global"][kind]:
            fail(f"R3 E (i) {kind}: global k8 reading")
        g_all = cell(kind, "8", "all", "global")
        if not (cell(kind, "8", "trace", "global") >= 0.5 * g_all and cell(kind, "8", "res", "global") >= 0.5 * g_all):
            fail(f"R3 E (i) {kind}: global k8 under trace / res below half its all-reference value")
        if rd["ii_layer_matched"][kind] != EXPECT_E["ii"][kind]:
            fail(f"R3 E (ii) {kind}")
        for k in ("8", "40"):
            if cell(kind, k, "ki", "lmrandom") > 0.25 * cell(kind, k, "ki", "global"):
                fail(f"R3 E (ii) {kind} k{k}: layer-matched knock-in above a quarter of global")
        x = rd["iii_null"][kind]
        lab = "sets stable" if x["top8"] >= 6 and x["top40"] >= 30 else ("sets change" if x["top8"] <= 4 or x["top40"] <= 24 else "partial")
        robust = cell(kind, "8", "ki", "global_tn") >= cell(kind, "8", "ki", "global") - 0.1
        pools = "pools stand" if x["training_pool_overlap_top40"] >= 30 else "pool caveat"
        if (lab, robust, pools) != (x["reading"], x["set_level_effect_robust"], x["training_pools"]) or \
                (lab, robust, pools) != EXPECT_E["iii"][kind]:
            fail(f"R3 E (iii) {kind}: re-derived {(lab, robust, pools)}, stored {x}")
        kt = KTOK[kind]
        R.add(("IcE", kt, "TopEight"), x["top8"], str(x["top8"]), stat="top-8 overlap, top-letter vs random-letter NULL ranking (HD-001)",
              src=src, section=sec)
        R.add(("IcE", kt, "TopForty"), x["top40"], str(x["top40"]), stat="top-40 overlap (HD-001)", src=src, section=sec)
        R.add(("IcE", kt, "PoolForty"), x["training_pool_overlap_top40"], str(x["training_pool_overlap_top40"]),
              stat="re-ranked HD-002 top-40 shared with the distillation pool (HD-002 random-letter ranking)", src=src, section=sec)
        R.add(("IcE", kt, "Reading"), x["reading"], x["reading"], stat="(iii) reading", src=src, section=sec)
        rk = e["rerank_HD-001"]["kinds"][kind]
        if not rk["reproduced_stored_ranking"] or not e["rerank_HD-002"]["kinds"][kind]["reproduced_stored_ranking"]:
            fail(f"R3 E {kind}: the stored ranking did not reproduce")
        R.add(("IcE", kt, "Spearman"), rk["spearman_Ic_vs_Ic_top"], fnum(rk["spearman_Ic_vs_Ic_top"], 2),
              stat="Spearman of I_c under the two NULLs, all 1600 heads (HD-001)", src=src, section=sec)
        R.add(("IcE", kt, "NegNull"), rk["top16_with_null_random_negative"], str(rk["top16_with_null_random_negative"]),
              stat="stored top-16 heads with negative random-letter I_NULL", src=src, section=sec)
        f = rd["iv_floor"][kind]
        fl, raw = f["floored_vs_raw_k8"]
        if (abs(fl - raw) <= 0.1) != f["robust"] or f["robust"] != EXPECT_E["iv_robust"][kind]:
            fail(f"R3 E (iv) {kind}: floor robustness")
        if abs(fl - cell(kind, "8", "all", "global")) > 1e-9 or abs(raw - cell(kind, "8", "all", "global", "nec_raw")) > 1e-9:
            fail(f"R3 E (iv) {kind}: the reading's values are not the table's")
        if (f["top40_flip_share_median"] >= 0.5) != EXPECT_E["iv_flips_stand"][kind]:
            fail(f"R3 E (iv) {kind}: top-40 flips reading")
        R.add(("IcE", kt, "Flips"), f["top40_flip_share_median"], fnum(f["top40_flip_share_median"], 2),
              stat="median per-note share of events the top-40 ablation flips (target no longer the argmax)", src=src, section=sec)
    for hd, ht in (("rerank_HD-001", "HDOne"), ("rerank_HD-002", "HDTwo")):
        nm = e[hd]["null_margins"]
        for k, t in (("random_letter", "Rand"), ("top_letter", "Top")):
            R.add(("IcE", ht, "NullMargin", t), nm[k]["median"], fsgn(nm[k]["median"], 2), stat=f"{k} NULL margin, median (nats)",
                  src=src, section=sec)
            R.add(("IcE", ht, "NullNeg", t), nm[k]["frac_negative"], fpct(nm[k]["frac_negative"]), stat=f"{k} NULL margins below 0",
                  src=src, section=sec)
    vr = e["validity_replicate"]
    R.add(("IcE", "ReplEvents"), vr["clean_n"], fint(vr["clean_n"]), stat="events in the replicate check", src=src, section=sec)
    R.add(("IcE", "ReplWorst"), vr["cells_new_vs_stored"]["_worst_abs_diff"], fnum(vr["cells_new_vs_stored"]["_worst_abs_diff"], 2),
          stat="largest |new - stored| over the replicated cells (medians over notes)", src=src, section=sec)

    # Table 1 (main text): floored necessity (whole-prompt mean) and knock-in at k = 8, 40; P1 = the top-letter NULL ranking
    hdr = [r" & \multicolumn{4}{c}{\Pone{} (chapter)$^{\dagger}$} & \multicolumn{4}{c}{\Ptwo{} (character)} & "
           r"\multicolumn{4}{c}{\Ptwoc{} (contrastive)} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
           r"$k$ & global & random & layer & bottom & global & random & layer & bottom & global & random & layer & bottom \\"]
    body = [("panel", r"\textit{Necessity: share of the clean margin destroyed by mean-ablating the set (denominator floored at 1 nat)}", 13)]
    for k in ("8", "40"):
        row = [k]
        for kind in KTOK:
            g, bt = ("global_tn", "bottom_tn") if kind == "P1" else ("global", "bottom")
            row += [reg(kind, k, "all", s) for s in (g, "random", "lmrandom", bt)]
        body.append(row)
    body += ["mid", ("panel", r"\textit{Sufficiency by knock-in: share of the clean decision restored in another patient's context}", 13)]
    for k in ("8", "40"):
        row = [k]
        for kind in KTOK:
            g, bt = ("global_tn", "bottom_tn") if kind == "P1" else ("global", "bottom")
            row += [reg(kind, k, "ki", s) for s in (g, "random", "lmrandom", bt)]
        body.append(row)
    T["tab_faith_icml.tex"] = pn.tabular(
        "@{}r cccc cccc cccc@{}", hdr, body, pre=r"\setlength{\tabcolsep}{3.5pt}",
        note="Table 1 (ICML R3): DT-015 run E's pass on HD-001 (scripts/dt015/read_e.py). Necessity per event (clean - ablated) /\n"
             "max(|clean|, 1 nat), whole-prompt mean ablation, mean per note, median over notes; knock-in median over notes.\n"
             "P1 global / bottom = the top-letter NULL ranking (reading iii: Table 1 re-ranked at P1); P2 / P2C = the stored ranking.\n"
             "layer = each global head replaced by a random head of its own layer (lmrandom).")
    # the full re-read (appendix)
    hdr = [r" & & \multicolumn{3}{c}{necessity, floored} & necessity & knock-in \\",
           r"\cmidrule(lr){3-5}",
           r"kind & $k$ / set & mean & trace & resample & raw & \\"]
    body = []
    for kind in KTOK:
        for k in ("3", "8", "40", "100"):
            for s in ("global", "global_tn", "random", "lmrandom", "bottom", "bottom_tn"):
                has_ref = s not in ("global_tn", "bottom_tn")
                body.append([r"\%s" % {"P1": "Pone", "P2": "Ptwo", "P2C": "Ptwoc"}[kind], f"{k} / " + {
                    "global": "global", "global_tn": r"global$^{\dagger}$", "random": "random", "lmrandom": "layer-matched",
                    "bottom": "bottom", "bottom_tn": r"bottom$^{\dagger}$"}[s],
                    reg(kind, k, "all", s), reg(kind, k, "trace", s) if has_ref else "---",
                    reg(kind, k, "res", s) if has_ref else "---", reg(kind, k, "all", s, "nec_raw"), reg(kind, k, "ki", s)])
            body.append("mid")
    T["tab_e_full.tex"] = pn.tabular(
        "@{}l l ccc c c@{}", hdr, pn.strip_trailing_mid(body), pre=r"\scriptsize\setlength{\tabcolsep}{3pt}",
        note="DT-015 run E (HD-001, 100 notes): necessity floored at 1 nat under three ablation references (mean = whole-prompt mean;\n"
             "trace = mean over the note's trace positions; resample = the donor's head outputs at its matched event), the raw\n"
             "(unfloored) value, and knock-in; medians over notes. dagger: ranked with the top-letter NULL.")
    LOG(f"R3: {len(R.order) - n0} numbers from runs A-E; tables tab_faith_icml.tex, tab_e_full.tex")
    return len(R.order) - n0
