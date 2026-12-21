#!/usr/bin/env python3
r"""The paper's numbers for the ICML 2027 version's new results: DT-011-USE (what the student's decision heads are good for:
evidence localization on MDACE and CodiEsp, error flagging), DT-012 Part T (targets that need no characterization), DT-012 Parts
P / S / I (fp32 SmolLM3-3B, the bf16 CoT-KD seeds on SmolLM3-3B, interaction-only MISTILL) and DT-013 (circuit distillation, MCD, as
a baseline). Called by paper_numbers.main() after paper_numbers_dt009; never run on its own.

No statistic is computed here. Every number is a field of a stored, locked reader output:
  DT-011/USE_RESULT_A_mdace.json, USE_RESULT_A_test250.json, USE_RESULT_B.json      scripts/dt011/use_read.py (read lock c0ca0298)
  DT-011/USE_RESULT_AMEND.json      scripts/dt011/use_read_amend.py   (amendments 1 and 3: uniform attention s0, Feature-KD s0-s2)
  DT-011/USE_RESULT_AMEND4.json     scripts/dt011/use_read_amend4.py  (amendment 4: each arm at its selected lambda)
  DT-011/USE_RESULT_AMEND5.json     scripts/dt011/use_read_amend5.py  (amendment 5: MISTILL - RandHeads at equal lambda)
  DT-012/T_RESULT.json              scripts/dt012/read_t.py           (Part T, option C; read lock DT-012/T_READ_LOCK.json)
  DT-012/PSI_RESULT.json            the Part P / S / I reader         (absent -> every P/S/I macro is pending)
  DT-013/RESULT.json                scripts/dt013/read_dt013.py       (read lock DT-013/READ_LOCK.json)

Macro families (all \NIc...):
  \NIcUseA<cell><field>   Part A on MDACE (A) / CodiEsp test250 (Cx); \NIcUseB...  Part B; \NIcUseAm<1|4|5>...  the amendments.
    Fields: Mean, Lo, Hi (95% interval), Med, Pos / Neg / Zero (inputs with a positive / negative / zero difference), SignP, N.
    The use_read.py cell 'rand_fp32_matched' is, by amendment 4's correction, bf16 MISTILL (lambda 0.1) - bf16 RandHeads (lambda 0.3):
    its macros are \NIcUseARhPtThree... (never 'fp32').
  \NIcT<Smol|Qwen><variant><field>   Part T; variants TEven, TConst, TShuffle, TAttn, TEqual, RandHeadsL; Pre... the precondition.
    Fields: SharePooled, ShareSZero/One/Two, VsCot{Mean,Lo,Hi}, VsMis{Mean,Lo,Hi,Higher,Lower}, PairsBelow / PairsAbove (of the nine
    variant-seed x MISTILL-seed pairs), Reading (supported / not needed / partial), KEightVsMis..., PTwoVsMis..., VsRh..., VsBase...,
    TaskVsMis..., TaskVsCot..., ValidMin / ValidMax (valid-answer rate over the three seeds, in %).
  \NIcMcd<arm><field>     DT-013; arms ArmOneA (CoT-KD + MCD - CoT-KD), ArmOneB (MISTILL - CoT-KD + MCD), LenMatched..., ArmTwo...,
    ArmThree... (MISTILL + MCD - MISTILL), ArmThreeVsMcd...; task rows Task...; guards.
  \NIcPsi<P|S|I>...       DT-012 Parts P / S / I.
Tables: tab_partt.tex (Table tab:app-partt), tab_mcd.tex (Table tab:app-mcd).

Checks (the run fails rather than print numbers beside a sentence they contradict):
  - every reading is re-derived here from the stored fields by the plan's rule and must equal the reader's stored label AND the label
    the paper's prose was written for (EXPECT_* below): Part T per PLAN/DT-012-T.md §3 (supported = share <= 0.30 on all three seeds and
    below on all nine pairs; not needed = pooled share >= 0.80 and below on none; partial otherwise); DT-013 per PLAN/DT-013-MCD.md §5;
    DT-011 per PLAN/DT-011-USE.md (primary detected = interval above 0; meaningful as use_read.py sets it);
  - every Part T contrast is on 150 notes; every DT-011 Part A cell on the input count of its batch;
  - DT-013's guards (mcd_none = 0 in every MCD run; stage-1 losses fall) all OK.
"""
from __future__ import annotations

from pathlib import Path

N_T = 150
STOK = {"SmolLM3-3B": "Smol", "Qwen3-4B": "Qwen"}
VTOK = {"T-even": "TEven", "T-const": "TConst", "T-shuffle": "TShuffle", "T-attn": "TAttn", "T-equal": "TEqual",
        "RandHeads-L": "RandHeadsL"}
VTEX = {"T-even": "T-even (even region mass)", "T-const": "T-const (constant interaction)", "T-shuffle": "T-shuffle (targets shuffled)",
        "T-attn": "T-attn (heads chosen by attention)", "T-equal": "T-equal (equal head weights)",
        "RandHeads-L": r"\randheads{}, layer-matched"}
# The readings the paper's prose states (PLAN/DT-012-T.md §3 applied by read_t.py, read 2026-12-18; checked, never assumed)
EXPECT_T = {"SmolLM3-3B": {"T-even": "supported", "T-const": "supported", "T-shuffle": "supported", "T-attn": "not needed",
                           "T-equal": "supported", "RandHeads-L": "partial"},
            "Qwen3-4B": {"T-even": "supported", "T-const": "supported", "T-shuffle": "not needed", "T-attn": "supported",
                         "T-equal": "supported", "RandHeads-L": "supported"}}
SHARE_SUP, SHARE_NN = 0.30, 0.80          # PLAN/DT-012-T.md §3
NONINF = -0.02                            # PLAN/DT-013-MCD.md §5 (the MuSiQue-Ans margin)
EXPECT_MCD = dict(mcd_installs=False, mistill_ahead=True, arm1_task_noninf=True, arm2_detected=False, arm3_adds=False,
                  arm3_does_not_interfere=False)
SEED_TOK = ("SZero", "SOne", "STwo")


def run(pn, A: Path, out: Path, T: dict, F: dict, own=None):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, jload = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.jload

    def fail(msg):
        raise RuntimeError("ICML numbers: " + msg)

    def load(rel):
        p = A / rel
        j = jload(p)
        if j is None:
            fail(f"{p} absent or unreadable")
        return j

    def interval(toks, d, sec, src, stat, signed=True, dec=3):
        """Mean, Lo, Hi of a stored {mean|delta|contrast, ci95} record."""
        v = d.get("mean", d.get("delta", d.get("contrast")))
        lo, hi = d["ci95"]
        f = fsgn if signed else fnum
        R.add(toks + ("Mean",), v, f(v, dec), stat=stat, src=src, section=sec)
        R.add(toks + ("Lo",), lo, f(lo, dec), stat=stat + " (95% lower)", src=src, section=sec)
        R.add(toks + ("Hi",), hi, f(hi, dec), stat=stat + " (95% upper)", src=src, section=sec)
        return v, lo, hi

    def ci_txt(v, lo, hi, dec=3):
        return f"{fsgn(v, dec)} [{fsgn(lo, dec)}, {fsgn(hi, dec)}]"

    # ================================================================ DT-011-USE
    sec = ("ICML: DT-011-USE -- what the student's decision heads are good for (Part A evidence localization on MDACE and CodiEsp; "
           "Part B error flagging; amendments 1, 3, 4, 5); artifacts/DT-011/USE_RESULT*.json")
    a = load("DT-011/USE_RESULT_A_mdace.json")
    cx = load("DT-011/USE_RESULT_A_test250.json")
    b = load("DT-011/USE_RESULT_B.json")
    am1 = load("DT-011/USE_RESULT_AMEND.json")
    am4 = load("DT-011/USE_RESULT_AMEND4.json")
    am5 = load("DT-011/USE_RESULT_AMEND5.json")

    def use_cell(toks, d, src, n_expect, what):
        if d.get("n_inputs") != n_expect:
            fail(f"{what}: {d.get('n_inputs')} inputs, expected {n_expect}")
        interval(toks, d, sec, src, what + ", mean over inputs, input bootstrap")
        if "median" in d:
            R.add(toks + ("Med",), d["median"], fsgn(d["median"]), stat=what + ", median", src=src, section=sec)
        if "sign" in d:
            s = d["sign"]
            for k, t in (("pos", "Pos"), ("neg", "Neg"), ("zero", "Zero")):
                R.add(toks + (t,), s[k], fint(s[k]), stat=what + f", inputs with a {k} difference", src=src, section=sec)
            R.add(toks + ("SignP",), s["p_two_sided"], fp(s["p_two_sided"]), stat=what + ", two-sided sign test", src=src, section=sec)
        R.add(toks + ("N",), d["n_inputs"], fint(d["n_inputs"]), stat=what + ", inputs", src=src, section=sec)

    for tag, j, src in (("A", a, "DT-011/USE_RESULT_A_mdace.json"), ("Cx", cx, "DT-011/USE_RESULT_A_test250.json")):
        n = j["primary"]["n_inputs"]
        v = j["validity"]
        if not v["met"]:
            fail(f"Part A {tag}: validity not met")
        for k, t in (("teacher_MAP", "TeacherMAP"), ("random_expected_AP", "RandExpAP")):
            R.add(("IcUse", tag, t), v[k]["mean"], fnum(v[k]["mean"]), stat=f"{k} mean over inputs", src=src, section=sec)
        use_cell(("IcUse", tag, "TeacherMinusRand"), v["teacher_minus_random"], src, n, "teacher MAP - random-expected AP")
        p = j["primary"]
        use_cell(("IcUse", tag, "Prim"), p, src, n, p["cell"])
        det = p["ci95"][0] > 0
        if det != p["detected"]:
            fail(f"Part A {tag}: detected flag disagrees with the interval")
        for s, t in zip(("0", "1", "2"), SEED_TOK):
            m = p["per_seed_pair_median"][s]
            R.add(("IcUse", tag, "Prim", t, "Med"), m, fsgn(m), stat=f"seed pair {s} median", src=src, section=sec)
        R.add(("IcUse", tag, "Prim", "Wilcoxon"), p["wilcoxon_p"], fp(p["wilcoxon_p"]), stat="Wilcoxon p", src=src, section=sec)
        c = j["competitiveness"]
        R.add(("IcUse", tag, "MistillMAP"), c["bf16_mistill_MAP"], fnum(c["bf16_mistill_MAP"]), stat="bf16 MISTILL MAP (3 seeds)", src=src, section=sec)
        R.add(("IcUse", tag, "BmMAP"), c["bm25_MAP"], fnum(c["bm25_MAP"]), stat="BM25 MAP", src=src, section=sec)
        if c["not_competitive"]:
            fail(f"Part A {tag}: not competitive with BM25")
    # the expected readings
    if not (a["primary"]["detected"] and a["primary"]["meaningful"]):
        fail("Part A MDACE: the primary is no longer detected-and-meaningful")
    if not (cx["primary"]["detected"] and not cx["primary"]["meaningful"]):
        fail("Part A CodiEsp: expected detected, not meaningful")
    src = "DT-011/USE_RESULT_A_mdace.json"
    use_cell(("IcUse", "A", "RhBf"), a["primary"]["randheads_bf16"], src, 264,
             "bf16 MISTILL (3 seeds) - bf16 RandHeads (4 runs, lambda 0.1) | own | window | MAP")
    SECA = {"bf16|own|window|R@3": "RThree", "bf16|own|P1|AP": "POne", "bf16|own|P2C|AP": "PTwoC", "bf16|sup|window|AP": "Sup",
            "bf16|random|window|AP": "Random", "bf16|own_cx|window|AP": "OwnCx",
            "fp32|own|window|AP": "FpWin", "fp32|own|window|R@3": "FpRThree", "fp32|own|P1|AP": "FpPOne", "fp32|own|P2C|AP": "FpPTwoC",
            "rand_fp32_matched|own|window|AP": "RhPtThreeWin", "rand_fp32_matched|own|window|R@3": "RhPtThreeRThree",
            "rand_fp32_matched|own|P1|AP": "RhPtThreePOne", "rand_fp32_matched|own|P2C|AP": "RhPtThreePTwoC"}
    for k, t in SECA.items():
        d = a["secondary"][k]
        what = k.replace("rand_fp32_matched", "bf16 MISTILL l0.1 - bf16 RandHeads l0.3 (amendment 4: not fp32)")
        use_cell(("IcUse", "A", t), d, src, d["n_inputs"], what + " (MDACE)")
    L = a["levels"]
    for run_, t in (("Qwen3-4B__mech__s0", "MisSZero"), ("Qwen3-4B__vanilla_bf16__s0", "CotSZero"), ("base-Qwen3-4B", "Base")):
        g = L[run_]
        R.add(("IcUse", "A", "Lvl", t, "Own"), g["own"]["mean"], fnum(g["own"]["mean"]), stat=f"{run_} own-heads window MAP", src=src, section=sec)
        R.add(("IcUse", "A", "Lvl", t, "Grad"), g["grad_x_input_first_P1"]["mean"], fnum(g["grad_x_input_first_P1"]["mean"]),
              stat=f"{run_} gradient x input MAP", src=src, section=sec)
        use_cell(("IcUse", "A", "Lvl", t, "OwnMinusGrad"), g["own_minus_grad"], src, 264, f"{run_} own heads - gradient x input")
    R.add(("IcUse", "A", "Lvl", "Teacher"), L["teacher"]["teacher"]["mean"], fnum(L["teacher"]["teacher"]["mean"]),
          stat="teacher's decision heads, window MAP", src=src, section=sec)
    # Part B
    src = "DT-011/USE_RESULT_B.json"
    p = b["primary"]
    if p["detected"] or p["meaningful"]:
        fail("Part B: the primary is no longer 'not detected'")
    if (p["ci95"][0] > 0) != p["detected"]:
        fail("Part B: detected flag disagrees with the interval")
    interval(("IcUse", "B", "Prim"), p, sec, src, p["cell"] + ", note bootstrap")
    R.add(("IcUse", "B", "Prim", "DeltaMis"), p["delta_mistill"], fsgn(p["delta_mistill"]), stat="AUC gain of the head features for MISTILL",
          src=src, section=sec)
    R.add(("IcUse", "B", "Prim", "N"), p["n_notes"], fint(p["n_notes"]), stat="notes", src=src, section=sec)
    interval(("IcUse", "B", "Fp"), b["secondary_fp32"], sec, src, "fp32 MISTILL (l0.01) - fp32 CoT-KD, Part B")
    # amendments 1 / 3 (descriptive)
    src = "DT-011/USE_RESULT_AMEND.json"
    EX1 = {("A_mdace", "uniform_attention_s0"): "above", ("A_mdace", "feature_kd_3seed_avg"): "above",
           ("B", "uniform_attention_s0"): "not distinguished", ("B", "feature_kd_3seed_avg"): "not distinguished"}
    for (part, arm), lab in EX1.items():
        d = am1[part][arm]
        if d["label"] != lab:
            fail(f"amendment 1/3 {part} {arm}: label {d['label']!r}, expected {lab!r}")
        t = ("IcUse", "AmOne", "A" if part == "A_mdace" else "B", "Uniform" if arm.startswith("uniform") else "FeatKD")
        if part == "A_mdace":
            use_cell(t, d, src, 264, d["cell"] + f" ({arm})")
        else:
            interval(t, d, sec, src, d["cell"] + f" ({arm})")
    # amendment 4 (each arm at its own selected lambda)
    src = "DT-011/USE_RESULT_AMEND4.json"
    EX4 = {"sel_matched|own|window|AP": ("Win", "below"), "sel_matched|own|window|R@3": ("RThree", "not distinguished"),
           "sel_matched|own|P1|AP": ("POne", "below"), "sel_matched|own|P2C|AP": ("PTwoC", "not distinguished"),
           "sel_matched|sup|window|AP": ("Sup", "below"), "sel_matched|random|window|AP": ("Random", "below"),
           "sel_mistill_minus_cotkd_bf16|own|window|AP": ("MisVsCot", "above")}
    for k, (t, lab) in EX4.items():
        d = am4["A_mdace"][k]
        if d["label"] != lab:
            fail(f"amendment 4 {k}: label {d['label']!r}, expected {lab!r}")
        use_cell(("IcUse", "AmFour", t), d, src, d["n_inputs"], "MISTILL l0.03 - RandHeads l0.3 (selected lambdas) " + k)
    d = am4["B"]["sel_matched"]
    if d["label"] != "not distinguished":
        fail("amendment 4 Part B: label changed")
    interval(("IcUse", "AmFour", "B"), d, sec, src, d["cell"])
    # amendment 5 (equal lambda)
    src = "DT-011/USE_RESULT_AMEND5.json"
    LTOK = {"eq_l0.1": "LPtOne", "eq_l0.3": "LPtThree", "eq_l0.03": "LPtZeroThree", "eq_l0.03_mis3": "LPtZeroThreeMisThree"}
    MTOK = {"own|window|AP": "Win", "own|window|R@3": "RThree", "own|P1|AP": "POne", "own|P2C|AP": "PTwoC"}
    labs = []
    for k, d in am5["A_mdace"].items():
        l_, m_ = k.split("|", 1)
        use_cell(("IcUse", "AmFive", LTOK[l_], MTOK[m_]), d, src, d["n_inputs"], f"MISTILL - RandHeads at equal lambda {k}")
        labs.append((k, d["label"]))
    if any(l_ == "below" for _, l_ in labs):
        fail("amendment 5: a 'below' cell appeared")
    lt = [l_ for k, l_ in labs if not k.startswith("eq_l0.03_mis3")]
    R.add(("IcUse", "AmFive", "CellsAbove"), sum(l_ == "above" for l_ in lt), str(sum(l_ == "above" for l_ in lt)),
          stat="seed-matched equal-lambda cells labelled above (3 lambdas x 4 metrics)", src=src, section=sec)
    R.add(("IcUse", "AmFive", "Cells"), len(lt), str(len(lt)), stat="seed-matched equal-lambda cells", src=src, section=sec)
    R.add(("IcUse", "AmFive", "CellsAboveAll"), sum(l_ == "above" for _, l_ in labs), str(sum(l_ == "above" for _, l_ in labs)),
          stat="all equal-lambda cells labelled above, incl. MISTILL three seeds vs RandHeads s0 at lambda 0.03", src=src, section=sec)
    R.add(("IcUse", "AmFive", "CellsAll"), len(labs), str(len(labs)), stat="all equal-lambda cells", src=src, section=sec)
    R.add(("IcUse", "AmFive", "CellsBelow"), sum(l_ == "below" for l_ in lt), str(sum(l_ == "below" for l_ in lt)),
          stat="cells labelled below", src=src, section=sec)
    nuse = sum(1 for k in R.items if k.startswith("IcUse."))

    # ================================================================ DT-012 Part T
    sec = ("ICML: DT-012 Part T -- targets that need no characterization (both students, bf16, lambda 0.1, three seeds); "
           "artifacts/DT-012/T_RESULT.json (scripts/dt012/read_t.py)")
    src = "DT-012/T_RESULT.json"
    tj = load("DT-012/T_RESULT.json")
    rows = []
    for S in ("SmolLM3-3B", "Qwen3-4B"):
        st = STOK[S]
        J = tj["students"][S]
        pre = J["precondition"]
        if not pre["met"] or pre["ci95"][0] <= 0 or pre["n"] != N_T:
            fail(f"Part T {S}: precondition not met / wrong n")
        interval(("IcT", st, "Pre"), pre, sec, src, "MISTILL - CoT-KD, P2C k40, note-clustered")
        for s, t in zip(pre["per_seed"], SEED_TOK):
            R.add(("IcT", st, "Pre", t), s["mean_delta"], fsgn(s["mean_delta"]), stat="seed pair mean", src=src, section=sec)
        interval(("IcT", st, "TaskMisVsCot"), J["task_f1_mistill_minus_cotkd"], sec, src, "micro-F1 MISTILL - CoT-KD, paired bootstrap")
        rows.append(("panel", r"\emph{%s}: \mistill{} $-$ \vanillakd{} %s" % (
            r"\smol" if S == "SmolLM3-3B" else r"\qwenfour", ci_txt(pre["mean"], *pre["ci95"])), 5))
        for V, d in J["variants"].items():
            vt = VTOK[V]
            pre_t = ("IcT", st, vt)
            sh = d["share_per_seed"]
            pairs = d["variant_minus_mistill"]["all_9_pairs"]
            if len(pairs) != 9 or any(p_["notes"] != N_T for p_ in pairs):
                fail(f"Part T {S} {V}: expected nine pairs on {N_T} notes")
            nb, na = sum(p_["below"] for p_ in pairs), sum(p_["above"] for p_ in pairs)
            below_every, below_any = nb == 9, nb > 0
            if (below_every, below_any) != (d["below_every_mistill_seed"], d["below_any_mistill_seed"]):
                fail(f"Part T {S} {V}: pair counts disagree with the stored flags")
            if all(x is not None and x <= SHARE_SUP for x in sh) and below_every:
                lab = "supported"
            elif d["share_pooled"] is not None and d["share_pooled"] >= SHARE_NN and not below_any:
                lab = "not needed"
            else:
                lab = "partial"
            if not (lab == d["reading"] == EXPECT_T[S][V]):
                fail(f"Part T {S} {V}: re-derived {lab!r}, stored {d['reading']!r}, prose expects {EXPECT_T[S][V]!r}")
            R.add(pre_t + ("SharePooled",), d["share_pooled"], fnum(d["share_pooled"], 2), stat="pooled share of MISTILL's gain", src=src, section=sec)
            for x, t in zip(sh, SEED_TOK):
                R.add(pre_t + ("Share", t), x, fnum(x, 2), stat="seed share", src=src, section=sec)
            R.add(pre_t + ("ShareMin",), min(sh), fnum(min(sh), 2), stat="smallest seed share", src=src, section=sec)
            R.add(pre_t + ("ShareMax",), max(sh), fnum(max(sh), 2), stat="largest seed share", src=src, section=sec)
            interval(pre_t + ("VsCot",), d["variant_minus_cotkd"]["clustered"], sec, src, "variant - CoT-KD, P2C k40, note-clustered")
            vm = d["variant_minus_mistill"]["clustered"]
            interval(pre_t + ("VsMis",), vm, sec, src, "variant - MISTILL, P2C k40, note-clustered")
            R.add(pre_t + ("VsMis", "Higher"), vm["higher"], fint(vm["higher"]), stat="notes higher than MISTILL", src=src, section=sec)
            R.add(pre_t + ("VsMis", "Lower"), vm["lower"], fint(vm["lower"]), stat="notes lower than MISTILL", src=src, section=sec)
            R.add(pre_t + ("VsMis", "SignP"), vm["sign_p"], fp(vm["sign_p"]), stat="sign test", src=src, section=sec)
            R.add(pre_t + ("PairsBelow",), nb, str(nb), stat="of 9 variant-seed x MISTILL-seed pairs, below", src=src, section=sec)
            R.add(pre_t + ("PairsAbove",), na, str(na), stat="of 9 pairs, above", src=src, section=sec)
            R.add(pre_t + ("Reading",), lab, lab, stat="PLAN/DT-012-T.md §3 reading", src=src, section=sec)
            bs = d["beside"]
            for k, t in (("k8_variant_minus_mistill", "KEightVsMis"), ("k8_variant_minus_cotkd", "KEightVsCot"),
                         ("P2_k40_variant_minus_mistill", "PTwoVsMis"), ("P2_k40_variant_minus_cotkd", "PTwoVsCot"),
                         ("vs_untrained", "VsBase"), ("task_f1_variant_minus_mistill", "TaskVsMis"),
                         ("task_f1_variant_minus_cotkd", "TaskVsCot")):
                interval(pre_t + (t,), bs[k], sec, src, k + " (beside; decides nothing)")
            interval(pre_t + ("VsRh",), bs["vs_randheads_l0.1"]["clustered"], sec, src, "variant - RandHeads (lambda 0.1), P2C k40 (beside)")
            va = list(bs["valid_answer_rate"].values())
            R.add(pre_t + ("ValidMin",), min(va), pn.fpct(min(va)), stat="lowest valid-answer rate over seeds", src=src, section=sec)
            R.add(pre_t + ("ValidMax",), max(va), pn.fpct(max(va)), stat="highest valid-answer rate over seeds", src=src, section=sec)
            shtxt = f"{fnum(d['share_pooled'], 2)} ({fnum(min(sh), 2)} to {fnum(max(sh), 2)})"
            rows.append([VTEX[V], shtxt, ci_txt(vm["mean"], *vm["ci95"]), f"{nb} / {na}", lab])
        rows.append("mid")
    T["tab_partt.tex"] = pn.tabular(
        "@{}l c c c l@{}",
        [r" & share of \mistill's gain & $-$ \mistill{} & pairs & \\",
         r"Target & pooled (seed range) & \Ptwoc{} $k{=}40$ [95\%] & below / above & reading \\"],
        pn.strip_trailing_mid(rows), pre=r"\setlength{\tabcolsep}{4pt}", wrap=True,
        note="DT-012 Part T (scripts/dt012/read_t.py; PLAN/DT-012-T.md §3). Share = mean(variant - CoT-KD) / mean(MISTILL - CoT-KD), own-heads\n"
             "P2C recovery at k = 40; pooled = ratio of the note-clustered means. '- MISTILL' = note-clustered contrast over the three seed pairs.\n"
             "Pairs: of the nine variant-seed x MISTILL-seed pairs, how many are below / above (sign test p < 0.05, more notes lower / higher).")
    nT = sum(1 for k in R.items if k.startswith("IcT."))

    # ================================================================ DT-013
    sec = ("ICML: DT-013 -- circuit distillation (MCD) as a baseline on Qwen3-4B (official code); artifacts/DT-013/RESULT.json "
           "(scripts/dt013/read_dt013.py)")
    src = "DT-013/RESULT.json"
    mj = load("DT-013/RESULT.json")
    a1, a2, a3, g = mj["arm1"], mj["arm2"], mj["arm3"], mj["guards"]
    got = dict(mcd_installs=a1["mcd_installs"], mistill_ahead=a1["mistill_ahead"],
               arm1_task_noninf=a1["task_cotkd_mcd_minus_cotkd"]["non_inferior_at_-0.02"], arm2_detected=a2["detected"],
               arm3_adds=a3["adds_to_mistill"], arm3_does_not_interfere=a3["does_not_interfere"])
    rederived = dict(mcd_installs=a1["a_cotkd_mcd_minus_cotkd"]["ci95"][0] > 0,
                     mistill_ahead=a1["b_mistill_minus_cotkd_mcd"]["ci95"][0] > 0,
                     arm1_task_noninf=a1["task_cotkd_mcd_minus_cotkd"]["ci95"][0] > NONINF,
                     arm2_detected=a2["events_minus_cotkd"]["ci95"][0] > 0,
                     arm3_adds=a3["mech_mcd_minus_mistill"]["ci95"][0] > 0,
                     arm3_does_not_interfere=a3["mech_mcd_minus_mistill"]["mean"] >= NONINF)
    for k in EXPECT_MCD:
        if not (got[k] == rederived[k] == EXPECT_MCD[k]):
            fail(f"DT-013 {k}: stored {got[k]}, re-derived {rederived[k]}, prose expects {EXPECT_MCD[k]}")
    if not g["all_ok"] or not all(v["ok"] for v in g["mcd_none"].values()) or not all(v["ok"] for v in g["stage1"].values()):
        fail("DT-013: a guard failed")
    ARMS = (("ArmOneA", a1["a_cotkd_mcd_minus_cotkd"], r"\vanillakd{} + MCD $-$ \vanillakd", "3"),
            ("ArmOneB", a1["b_mistill_minus_cotkd_mcd"], r"\mistill{} $-$ (\vanillakd{} + MCD)", "3"),
            ("LenMatched", a1["lenmatched_sensitivity"]["lenmatched_minus_cotkd"], r"\vanillakd{} + MCD, length-matched $-$ \vanillakd", "1"),
            ("MisVsLenMatched", a1["lenmatched_sensitivity"]["mistill_minus_lenmatched"], r"\mistill{} $-$ length-matched MCD", "1"),
            ("ArmTwo", a2["events_minus_cotkd"], r"MCD at our events $-$ \vanillakd", "1"),
            ("ArmThree", a3["mech_mcd_minus_mistill"], r"\mistill{} + MCD $-$ \mistill", "1"),
            ("ArmThreeVsMcd", a3["mech_mcd_minus_cotkd_mcd"], r"\mistill{} + MCD $-$ (\vanillakd{} + MCD)", "1"))
    TASKS = {"ArmOneA": a1["task_cotkd_mcd_minus_cotkd"], "LenMatched": a1["lenmatched_sensitivity"]["task_lenmatched_minus_cotkd"],
             "ArmTwo": a2["task_events_minus_cotkd"], "ArmThree": a3["task_mech_mcd_minus_mistill"]}
    mrows = []
    for t, d, tex, nseed in ARMS:
        if d["n"] != N_T:
            fail(f"DT-013 {t}: {d['n']} notes")
        v, lo, hi = interval(("IcMcd", t), d, sec, src, tex.replace("\\", "") + ", P2C k40, note-clustered")
        for i, p_ in enumerate(d["per_pair"]):
            R.add(("IcMcd", t, SEED_TOK[i]), p_["mean_delta"], fsgn(p_["mean_delta"]), stat=f"pair {p_['a']} - {p_['b']}", src=src, section=sec)
        R.add(("IcMcd", t, "PairsPositive"), sum(p_["mean_delta"] > 0 for p_ in d["per_pair"]),
              str(sum(p_["mean_delta"] > 0 for p_ in d["per_pair"])), stat="seed pairs with a positive mean", src=src, section=sec)
        if t in TASKS:
            tv, tlo, thi = interval(("IcMcd", t, "Task"), TASKS[t], sec, src, "micro-F1, paired bootstrap")
            task = ci_txt(tv, tlo, thi)
        else:
            task = "---"
        mrows.append([tex, nseed, ci_txt(v, lo, hi), task])
    for k, t in (("k8_a", "ArmOneAKEight"), ("k8_b", "ArmOneBKEight"), ("P2_k40_a", "ArmOneAPTwo"), ("P2_k40_b", "ArmOneBPTwo")):
        interval(("IcMcd", t), a1["secondary"][k], sec, src, k + " (secondary)")
    va = a1["valid_answer_rate"]
    for arm, t in (("cotkd_mcd", "Mcd"), ("vanilla_bf16", "Cot")):
        xs = [v for k, v in va.items() if k.startswith(arm + "__")]
        R.add(("IcMcd", "Valid", t, "Min"), min(xs), pn.fpct(min(xs)), stat="lowest valid-answer rate", src=src, section=sec)
        R.add(("IcMcd", "Valid", t, "Max"), max(xs), pn.fpct(max(xs)), stat="highest valid-answer rate", src=src, section=sec)
    T["tab_mcd.tex"] = pn.tabular(
        "@{}l c c c@{}",
        [r" & seed & own-heads \Ptwoc{} $k{=}40$ & \microf{} \\", r"Contrast (\qwenfour, bf16) & pairs & [95\%] & [95\%] \\"],
        mrows, pre=r"\setlength{\tabcolsep}{4pt}", wrap=True,
        note="DT-013 (scripts/dt013/read_dt013.py; PLAN/DT-013-MCD.md §5): MCD from its official code, alpha 1e5, bf16, MISTILL at lambda 0.1.\n"
             "P2C: note-clustered mean over the seed pairs, 10,000-draw note bootstrap. micro-F1: per-note paired bootstrap (1,000 draws).")
    nM = sum(1 for k in R.items if k.startswith("IcMcd."))

    # ================================================================ DT-012 Parts P / S / I
    sec = ("ICML: DT-012 Parts P / S / I -- fp32 SmolLM3-3B, the bf16 CoT-KD seeds on SmolLM3-3B, interaction-only MISTILL; "
           "artifacts/DT-012/PSI_RESULT.json")
    if own is not None:
        run_own(pn, own, fail)
    psi = jload(A / "DT-012/PSI_RESULT.json")
    PSI_FIELDS = [("P", "Prim"), ("P", "Task"), ("S", "KForty"), ("S", "KEight"),
                  ("I", "SmolVsCot"), ("I", "SmolVsMis"), ("I", "SmolTaskVsMis"),
                  ("I", "QwenVsCot"), ("I", "QwenVsMis"), ("I", "QwenTaskVsMis")]
    if psi is None:
        for part, f in PSI_FIELDS:
            for x in ("Mean", "Lo", "Hi"):
                R.add(("IcPsi", part, f, x), None, desc=f"DT-012 Part {part} {f} {x}", section=sec)
        LOG("ICML: DT-012/PSI_RESULT.json absent -> P / S / I macros pending")
    else:
        run_psi(pn, psi, sec, interval, fail)
    n8 = run_8b(pn, A, T, interval, ci_txt, fail)
    run_sel_smol(pn, A, out, fail)
    nr2 = run_r2(pn, A, T, fail)
    LOG(f"ICML R2: {nr2} numbers from the zero-GPU reads")
    import paper_numbers_icml_r3 as R3   # ICML round 3: the Phase-1 runs A-E (DT-014, DT-015)
    R3.run_r3(pn, A, T, fail)
    LOG(f"ICML: {nuse} DT-011-USE, {nT} Part T, {nM} DT-013, {n8} 7-8B numbers; tables tab_partt.tex, tab_mcd.tex, tab_8b.tex")


def run_psi(pn, psi, sec, interval, fail):
    """DT-012 Parts P / S / I from the stored reader output (PLAN/DT-012-CONTROLS.md §2-§4)."""
    R, fint, fp = pn.R, pn.fint, pn.fp
    src = "DT-012/PSI_RESULT.json"
    EXPECT = dict(P_detected=True, P_meaningful=False, P_noninf=True, I_Smol="not supported", I_Qwen="supported")

    def cell(toks, d, what, counts=True):
        if d.get("n_notes", 150) != 150:
            fail(f"P/S/I {what}: {d.get('n_notes')} notes")
        v, lo, hi = interval(toks, {"mean": d["point"], "ci95": [d["lo"], d["hi"]]}, sec, src, what + f" ({d['label']})")
        if counts and "notes_higher" in d:
            R.add(toks + ("Higher",), d["notes_higher"], fint(d["notes_higher"]), stat="notes higher", src=src, section=sec)
            R.add(toks + ("Lower",), d["notes_lower"], fint(d["notes_lower"]), stat="notes lower", src=src, section=sec)
            R.add(toks + ("SignP",), d["sign_p"], fp(d["sign_p"]), stat="sign test", src=src, section=sec)
        for x, t in zip(d.get("per_seed_pair_points", []), SEED_TOK):
            R.add(toks + (t,), x, pn.fsgn(x), stat="seed pair point", src=src, section=sec)
        return v, lo, hi

    def rates(toks, dd, what):
        xs = list(dd.values())
        R.add(toks + ("Min",), min(xs), pn.fpct(min(xs)), stat=what + ", lowest over seeds", src=src, section=sec)
        R.add(toks + ("Max",), max(xs), pn.fpct(max(xs)), stat=what + ", highest over seeds", src=src, section=sec)

    # ---- Part P (lambda* 0.001) and its beside row (lambda 0.003, the pre-extension pick)
    for key, tok in (("P", "P"), ("P_beside_l0.003", "PBeside")):
        P = psi[key]
        v, lo, hi = cell(("IcPsi", tok, "Prim"), P["primary"], f"fp32 MISTILL ({P['arm']}) - fp32 CoT-KD, P2C k40, note-clustered")
        det = lo > 0
        mean_ok = det and v >= 0.10 and all(x > 0 for x in P["primary"]["per_seed_pair_points"])
        if (det, mean_ok) != (P["detected"], P["meaningful"]):
            fail(f"P/S/I {key}: detected / meaningful re-derived {det}/{mean_ok}, stored {P['detected']}/{P['meaningful']}")
        t = P["task"]
        tv, tlo, thi = cell(("IcPsi", tok, "Task"), t, "micro-F1 fp32 MISTILL - fp32 CoT-KD, per-note bootstrap", counts=False)
        if (tlo > -0.02) != P["task_noninferior_m0.02"]:
            fail(f"P/S/I {key}: non-inferiority flag disagrees with the interval")
        if key == "P" and (det, mean_ok, tlo > -0.02) != (EXPECT["P_detected"], EXPECT["P_meaningful"], EXPECT["P_noninf"]):
            fail("P/S/I P: the reading changed from the one the prose states (detected, not meaningful, non-inferior)")
        R.add(("IcPsi", tok, "Detected"), "yes" if det else "no", "yes" if det else "no", stat="interval above 0", src=src, section=sec)
        R.add(("IcPsi", tok, "Meaningful"), "yes" if mean_ok else "no", "yes" if mean_ok else "no",
              stat="detected AND point >= 0.10 AND every seed pair > 0", src=src, section=sec)
        sec2 = P["secondary"]
        cell(("IcPsi", tok, "KEight"), sec2["P2C_k8"], "P2C k8")
        cell(("IcPsi", tok, "PTwo"), sec2["P2_k40"], "P2 k40")
        cell(("IcPsi", tok, "MisVsBase"), sec2["mistill_vs_untrained"], "fp32 MISTILL - untrained, P2C k40")
        cell(("IcPsi", tok, "CotVsBase"), sec2["cotkd_vs_untrained"], "fp32 CoT-KD - untrained, P2C k40")
        rates(("IcPsi", tok, "Valid", "Mis"), P["valid_answer_rate"]["mistill"], "valid-answer rate, fp32 MISTILL")
        rates(("IcPsi", tok, "Valid", "Cot"), P["valid_answer_rate"]["cotkd"], "valid-answer rate, fp32 CoT-KD")
        for arm, at in (("mistill", "Mis"), ("cotkd", "Cot")):
            for s_, st in zip(("s0", "s1", "s2"), SEED_TOK):
                x = P["micro_f1"][arm][s_]
                R.add(("IcPsi", tok, "Fone", at, st), x, pn.fnum(x), stat=f"micro-F1 {arm} {s_}", src=src, section=sec)
    # ---- Part S
    S = psi["S"]
    # the pipeline's own note-clustered mirror (Table 45's seed-matched line, three pairs now) must equal the stored read
    for key, d in (("Pool.Smol.MistillVsVanillaBfThree.PTwoC.Cluster", S["k40"]), ("Pool.Smol.MistillVsVanillaBfThree.PTwoC.KEight.Cluster", S["k8"])):
        it = R.items.get(key + ".Mean")
        if it is None or abs(it["value"] - d["point"]) > 1e-9 or R.items[key + ".Higher"]["value"] != d["notes_higher"]:
            fail(f"P/S/I S: {key} ({it and it['value']}) disagrees with PSI_RESULT S.k40 ({d['point']})")
    cell(("IcPsi", "S", "KForty"), S["k40"], "bf16 MISTILL - bf16 CoT-KD (three seeds), SmolLM3-3B, P2C k40")
    cell(("IcPsi", "S", "KEight"), S["k8"], "bf16 MISTILL - bf16 CoT-KD (three seeds), SmolLM3-3B, P2C k8")
    cell(("IcPsi", "S", "Task"), S["task"], "micro-F1 bf16 MISTILL - bf16 CoT-KD", counts=False)
    rates(("IcPsi", "S", "Valid", "Mis"), S["valid_answer_rate"]["mistill"], "valid-answer rate, bf16 MISTILL")
    rates(("IcPsi", "S", "Valid", "Cot"), S["valid_answer_rate"]["cotkd"], "valid-answer rate, bf16 CoT-KD")
    # ---- Part I
    for stu, st in (("SmolLM3-3B", "Smol"), ("Qwen3-4B", "Qwen")):
        I = psi["I"][stu]
        pre = ("IcPsi", "I", st)
        _, lo1, _ = cell(pre + ("VsCot",), I["vs_cotkd_k40"], "interaction-only - CoT-KD, P2C k40")
        cell(pre + ("VsCotKEight",), I["vs_cotkd_k8"], "interaction-only - CoT-KD, P2C k8")
        v2, _, _ = cell(pre + ("VsMis",), I["vs_mistill_k40"], "interaction-only - MISTILL, P2C k40")
        cell(pre + ("VsMisKEight",), I["vs_mistill_k8"], "interaction-only - MISTILL, P2C k8")
        _, lo3, _ = cell(pre + ("TaskVsMis",), I["task_vs_mistill"], "micro-F1 interaction-only - MISTILL", counts=False)
        cell(pre + ("TaskVsCot",), I["task_vs_cotkd"], "micro-F1 interaction-only - CoT-KD", counts=False)
        cond = (lo1 > 0, v2 > -0.02, lo3 > -0.02)
        lab = "supported" if all(cond) else "not supported"
        if not (lab == I["reading"] == EXPECT["I_" + st]) or tuple(I["conditions"].values()) != cond:
            fail(f"P/S/I I {stu}: re-derived {lab!r} {cond}, stored {I['reading']!r}, prose expects {EXPECT['I_' + st]!r}")
        R.add(pre + ("Reading",), lab, lab, stat="PLAN/DT-012-CONTROLS.md §4 reading", src=src, section=sec)
        rates(pre + ("Valid", "Io"), I["valid_answer_rate"]["interonly"], "valid-answer rate, interaction-only")


# ==================================================================== the 7-8B students (App. app:8b)
EIGHT = (("Qwen3-8B", "QwenEight", "0.1", "REBUTTAL/DT-006-8B/read_primary.md",
          "REBUTTAL/DT-006-8B/read_task_8b_vanilla_bf16.json", "REBUTTAL/DT-006-8B/read_task_8b_base.json"),
         ("Llama-3.1-8B-Instruct", "Llama", "0.03", "REBUTTAL/DT-006-STAGE1C/read_primary_llama_seeds01.md",
          "REBUTTAL/DT-006-STAGE1C/read_task_Llama-3.1-8B-Instruct.json",
          "REBUTTAL/DT-006-STAGE1C/read_task_base_Llama-3.1-8B-Instruct.json"),
         ("DeepSeek-R1-Distill-Llama-8B", "DeepSeek", "0.01", "REBUTTAL/DT-006-STAGE1C/read_primary_deepseek_seeds01.md",
          "REBUTTAL/DT-006-STAGE1C/read_task_DeepSeek-R1-Distill-Llama-8B.json",
          "REBUTTAL/DT-006-STAGE1C/read_task_base_DeepSeek-R1-Distill-Llama-8B.json"))
# the readings App. app:8b's prose states (DT-006 / DT-007 Stage F records; checked, never assumed)
EXPECT_F = {"Qwen3-8B": True, "Llama-3.1-8B-Instruct": False, "DeepSeek-R1-Distill-Llama-8B": False}   # Stage F primary detected
EXPECT_OWN = {"Qwen3-8B": "below", "Llama-3.1-8B-Instruct": "above", "DeepSeek-R1-Distill-Llama-8B": "level"}  # clustered, both seeds
def parse_m4_tables(text):
    """The tables m4_paired.py --markdown printed into a stored read file: [(header, [(label, row dict)])]."""
    import re
    num = r"([+-]?[\d.]+(?:e[+-]?\d+)?|nan)"
    rx = re.compile(r"^\| (.+?) \| (\d+) \| " + num + " / " + num + r" \| " + num + r" \| " + num + r" \[" + num + ", " + num
                    + r"\] \| (\d+) / (\d+) \| " + num + r" \|")
    tabs, cur = [], None
    for ln in text.splitlines():
        if ln.startswith("| M4 "):
            cur = (ln, [])
            tabs.append(cur)
            continue
        m = rx.match(ln)
        if m and cur is not None:
            g = m.groups()
            cur[1].append((g[0], dict(n=int(g[1]), med=float(g[4]), mean=float(g[5]), ci95=[float(g[6]), float(g[7])],
                                      higher=int(g[8]), lower=int(g[9]), sign_p=float(g[10]))))
        elif not ln.startswith("|") and ln.strip() and cur is not None and not ln.startswith("  coverage"):
            cur = None
    return tabs


def run_8b(pn, A, T, interval, ci_txt, fail):
    R, fnum, fsgn, fint, fp, jload = pn.R, pn.fnum, pn.fsgn, pn.fint, pn.fp, pn.jload
    sec = ("ICML App. app:8b: the 7-8B students (DT-006 Stage 1 / 1b / 1c own-heads and task reads; DT-007 Stage F evidence "
           "attention on MDACE); stored read files under artifacts/REBUTTAL/DT-006-8B/, REBUTTAL/DT-006-STAGE1C/, DT-007/F/")
    rows, n0 = [], len(R.order)
    for S, st, lam, prim, task_cot, task_base in EIGHT:
        pre = ("IcEight", st)
        mech, cot = f"{S}__mech_l{lam}", f"{S}__vanilla_bf16"
        # ---- own-heads P2C k = 40, MISTILL - CoT-KD, seed pairs 0 and 1 and note-clustered
        p = A / prim
        if not p.is_file():
            fail(f"8B: {p} absent")
        tabs = parse_m4_tables(p.read_text())
        want = {f"{mech}__s{s} − {cot}__s{s}" for s in (0, 1)}
        hit = [t for t in tabs if "P2C ki@40" in t[0] and {l for l, _ in t[1] if not l.startswith("note-clustered")} == want]
        if not hit:
            fail(f"8B {S}: no k = 40 table over both seed pairs in {prim}")
        rws = dict(hit[0][1])
        cl = next(r for l, r in hit[0][1] if l.startswith("note-clustered"))
        src = prim + " (m4_paired.py --cluster-notes, as printed)"
        for s, t in ((0, "SZero"), (1, "SOne")):
            r = rws[f"{mech}__s{s} − {cot}__s{s}"]
            if r["n"] != 150:
                fail(f"8B {S}: seed {s} pair on {r['n']} notes")
            interval(pre + ("Own", t), r, sec, src, f"own-heads P2C k40 MISTILL(l{lam}) - CoT-KD, seed pair {s}")
        interval(pre + ("Own",), cl, sec, src, f"own-heads P2C k40 MISTILL(l{lam}) - CoT-KD, note-clustered over seeds 0, 1")
        R.add(pre + ("Own", "Higher"), cl["higher"], fint(cl["higher"]), stat="notes higher", src=src, section=sec)
        R.add(pre + ("Own", "Lower"), cl["lower"], fint(cl["lower"]), stat="notes lower", src=src, section=sec)
        lab = "above" if cl["ci95"][0] > 0 else ("below" if cl["ci95"][1] < 0 else "level")
        if lab != EXPECT_OWN[S]:
            fail(f"8B {S}: own-heads clustered reads {lab!r}, the prose expects {EXPECT_OWN[S]!r}")
        if S == "Qwen3-8B":
            want = {f"{mech}__s{s} − {S}__mech_randheads_pool0_l{lam}__s{s}" for s in (0, 1)}
            hr = [t for t in tabs if "P2C ki@40" in t[0] and {l for l, _ in t[1] if not l.startswith("note-clustered")} == want]
            if not hr:
                fail("8B Qwen3-8B: no MISTILL - RandHeads k = 40 table")
            interval(pre + ("OwnVsRh",), next(r for l, r in hr[0][1] if l.startswith("note-clustered")), sec, src,
                     "own-heads P2C k40 MISTILL - RandHeads (pool 0), note-clustered")
        own_txt = ci_txt(cl["mean"], *cl["ci95"])
        # ---- task: levels and MISTILL - CoT-KD, MISTILL - untrained (read_dt.py --json, stored)
        tc, tb = jload(A / task_cot), jload(A / task_base)
        task = {}
        for name, j, f in (("CoT", tc, task_cot), ("Base", tb, task_base)):
            if j is None:
                R.add(pre + ("Task", "Read", name), None, desc=f"8B {S} stored task read {f}", section=sec)
                pn.LOG(f"8B {S}: {f} absent -> pending")
        armkey = lambda j, suf: next((k for k in (j or {}) if k.endswith(suf)), None)
        for t, suf, j, f in (("Mis", "__mech_l" + lam, tc or tb, task_cot), ("Cot", "__vanilla_bf16", tc or tb, task_cot),
                             ("Base", "__base", tb, task_base)):
            k = armkey(j, suf)
            if k is None:
                R.add(pre + ("Task", t), None, desc=f"8B {S} micro-F1 {t}", section=sec)
                continue
            v = j[k]["micro_f1"]["mean"]
            task[t] = v
            R.add(pre + ("Task", t), v, fnum(v), stat=f"{k} micro-F1, mean over {j[k]['micro_f1']['n_seeds']} seed(s)",
                  src=f, section=sec)
            R.add(pre + ("Task", t, "Seeds"), j[k]["micro_f1"]["n_seeds"], str(j[k]["micro_f1"]["n_seeds"]), stat="seeds", src=f, section=sec)
            R.add(pre + ("Valid", t), j[k]["answer_valid_rate"]["mean"], pn.fpct(j[k]["answer_valid_rate"]["mean"]),
                  stat="valid-answer rate", src=f, section=sec)
        for t, j, f, ref, arm in (("MisVsCot", tc, task_cot, "vanilla_bf16", "__mech_l" + lam),
                                  ("MisVsBase", tb, task_base, "base", "__mech_l" + lam),
                                  ("CotVsBase", tb, task_base, "base", "__vanilla_bf16")):
            k = armkey(j, arm)
            d = (j or {}).get(k, {}).get(f"micro_f1_vs_{ref}") if k else None
            if d is None:
                for x in ("Mean", "Lo", "Hi"):
                    R.add(pre + ("Task", t, x), None, desc=f"8B {S} task {t}", section=sec)
                continue
            interval(pre + ("Task", t), {"delta": d["delta"], "ci95": [d["ci_lo"], d["ci_hi"]]}, sec, f,
                     f"micro-F1 {arm} - {ref}, paired per-note bootstrap (read_dt.py)")
            task[t] = ci_txt(d["delta"], d["ci_lo"], d["ci_hi"])
        # ---- evidence attention, DT-007 Stage F (MDACE, own heads, window, L_gwin)
        f = f"DT-007/F/F_RESULT_{S}.json"
        fj = jload(A / f)
        if fj is None:
            fail(f"8B: {f} absent")
        dec = fj["decision"]
        if dec["primary"] != "own|window|L_gwin mistill_minus_cotkd" or not dec["teacher_valid"]:
            fail(f"8B {S}: Stage F primary / validity changed")
        if dec["detected"] != EXPECT_F[S] or (dec["ci95"][0] > 0) != dec["detected"]:
            fail(f"8B {S}: Stage F detected = {dec['detected']}, the prose expects {EXPECT_F[S]}")
        c = fj["contrasts"]["own|window|L_gwin"]
        ev = {}
        for k, t in (("mistill_minus_cotkd", "EvMisVsCot"), ("mistill_minus_untrained", "EvMisVsBase"),
                     ("cotkd_minus_untrained", "EvCotVsBase"), ("mistill_minus_randheads", "EvMisVsRh")):
            if k in c:
                v, lo, hi = interval(pre + (t,), c[k], sec, f, f"evidence attention (own | window | L_gwin) {k}, input bootstrap")
                ev[t] = ci_txt(v, lo, hi, 2)
                R.add(pre + (t, "N"), c[k]["n_inputs"], fint(c[k]["n_inputs"]), stat="MDACE inputs", src=f, section=sec)
        R.add(pre + ("EvReading",), dec["label"], dec["label"], stat="Stage F decision label", src=f, section=sec)
        tt = lambda k: task.get(k) if isinstance(task.get(k), str) else (fnum(task[k]) if k in task else pn.PEND)
        rows.append([r"\texttt{%s}" % S, lam, tt("Base"), tt("Cot"), tt("Mis"), tt("MisVsCot"), own_txt, ev.get("EvMisVsCot", "---"),
                     ev.get("EvCotVsBase", "---")])
    v = fj["validity"]["teacher_window_L_gwin"]
    interval(("IcEight", "EvTeacher"), v, sec, "DT-007/F/F_RESULT_*.json", "teacher's evidence attention (window L_gwin; Stage E)", signed=False, dec=2)
    T["tab_8b.tex"] = pn.tabular(
        "@{}l c c c c c c c c@{}",
        [r" & & \multicolumn{4}{c}{\microf} & own-heads \Ptwoc{} & \multicolumn{2}{c}{evidence attention (MDACE)} \\",
         r"Student & $\lambda$ & untrained & \vanillakd & \mistill & \mistill{} $-$ \vanillakd & \mistill{} $-$ \vanillakd & \mistill{} $-$ \vanillakd & \vanillakd{} $-$ untrained \\"],
        rows, pre=r"\setlength{\tabcolsep}{3pt}", wrap=True,
        note="The 7-8B students (DT-006 Stage 1 / 1b / 1c; DT-007 Stage F). micro-F1: read_dt.py over the 150 test notes, seeds averaged per note,\n"
             "paired per-note bootstrap. Own heads: m4_paired.py --cluster-notes over seed pairs 0 and 1 (P2C knock-in recovery, k = 40).\n"
             "Evidence attention: Stage F's E-B2 primary (own heads, window, L_gwin) on MDACE, input bootstrap.")
    return len(R.order) - n0


# ==================================================================== own-heads M4 cells of the DT-012 P / S / I runs
# Per seed: the names register_own gives (\NOwn<S><arm>S<seed><phase>Ki<k>, + Rand / Notes), M4 knock-in only: these cells have no
# read-side pass (readside.json, prefix share, M3), so register_own (which also reads those) is not called for them.
# Seed means over all three seeds: \NOwn<S><arm>SeedMeanThree<phase>Ki<k> (+ SeedSdThree), mean_sd's statistic
# (mean over seeds of the per-seed medians over notes; sd ddof 1). Seed-matched three-pair lines against MISTILL:
# \NPool<S>MistillVs<ref>Three<phase>Cluster..., cluster_register (Own.cluster, the m4_paired --cluster-notes mirror).
OWN_NEW = {"SmolLM3-3B": [("vanilla", [0, 1, 2], [2]), ("vanilla_bf16", [0, 1, 2], [1, 2]),
                          ("mech_fp32_l0.001", [0, 1, 2], [0, 1, 2]), ("mech_fp32_l0.003", [0, 1, 2], [0, 1, 2]),
                          ("mech_interonly_t1", [0, 1, 2], [0, 1, 2])],
           "Qwen3-4B": [("mech_interonly_t1", [0, 1, 2], [1, 2])]}


def run_own(pn, own, fail):
    import numpy as np
    R, read_m4, fnum, fsd = pn.R, pn.read_m4, pn.fnum, pn.fsd
    sec = ("ICML: own-heads M4 knock-in of the DT-012 P / S / I cells (M6-<cell>/faithfulness2.json; no read-side pass for these "
           "cells) and the three-seed seed means and seed-matched lines")
    for S, rows in OWN_NEW.items():
        for arm, seeds, new in rows:
            vals = {}
            for s in seeds:
                cell = pn.cellname(S, arm, s)
                m = own.m4(cell)
                if not m or m[1] != pn.N_TEST:
                    fail(f"own: M6-{cell} absent or not on {pn.N_TEST} notes")
                j = m[0]
                for ph in ("P2C", "P2", "P1"):
                    for k in (8, 40):
                        v = read_m4.cell(j, ph, "knockin", k, "global")
                        vals[(s, ph, k)] = v
                        toks = pn.own_tokens(S, arm, s) + (pn.PH_TOK[ph], "Ki" + pn.words(k))
                        if s in new and ".".join(toks) not in R.items:
                            R.add(toks, v, fnum(v), stat="M4 knock-in recovery, median over notes", src=f"read_m4.py (M6-{cell})", section=sec)
                    if s in new:
                        vr = read_m4.cell(j, ph, "knockin", 40, "random")
                        toks = pn.own_tokens(S, arm, s) + (pn.PH_TOK[ph], "KiForty", "Rand")
                        if ".".join(toks) not in R.items:
                            R.add(toks, vr, fnum(vr), stat="random-40 floor", src=f"read_m4.py (M6-{cell})", section=sec)
            for ph in ("P2C", "P2", "P1"):
                for k in (8, 40):
                    v = [vals[(s, ph, k)] for s in seeds]
                    mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
                    base = ("Own", pn.STOK[S], pn.ARM_TOK[arm])
                    R.add(base + ("SeedMeanThree", pn.PH_TOK[ph], "Ki" + pn.words(k)), mu, fnum(mu),
                          stat="mean over the three seeds of the per-seed medians over notes", src=f"read_m4.py (M6-{S}__{arm}__s0-2)", section=sec)
                    R.add(base + ("SeedSdThree", pn.PH_TOK[ph], "Ki" + pn.words(k)), sd, fsd(sd),
                          stat="between-seed sd (ddof 1), three seeds", src=f"read_m4.py (M6-{S}__{arm}__s0-2)", section=sec)
    # seed-matched three-pair lines against MISTILL (bf16, seeds 0-2): SmolLM3 CoT-KD fp32 / bf16
    for ref, rtok in (("vanilla", "VanillaThree"), ("vanilla_bf16", "VanillaBfThree")):
        pairs = [(f"SmolLM3-3B__mech__s{s}", f"SmolLM3-3B__{ref}__s{s}") for s in (0, 1, 2)]
        for ph in ("P2C", "P2", "P1"):
            for k in (40, 8):
                rc = own.cluster(pairs, ph, k)
                toks = ("Pool", "Smol", "MistillVs" + rtok, pn.PH_TOK[ph]) + (() if k == 40 else ("KEight",)) + ("Cluster",)
                pn.cluster_register(toks, rc, sec, f"m4_paired --cluster-notes mirror (M6-SmolLM3-3B__mech__s* vs __{ref}__s*, seed-matched)",
                                    f"SmolLM3 MISTILL - {ref} {ph} k{k}")


# ==================================================================== ICML round 2, track P0-REC: the zero-GPU reads
# Pre-registered in PLAN/ICML-R2-ZERO-GPU-READS.md; computed by scripts/icml_r2/read_r2.py and param_audit.py into
# artifacts/ICML-R2/{R2_RESULT,PARAM_AUDIT}.json. Nothing is computed here: every number is a stored field.
R2_TOK = {"SmolLM3-3B|mech|vanilla_bf16": "SmolBf", "SmolLM3-3B|mech_fp32_l0.001|vanilla": "SmolFp",
          "Qwen3-4B|mech|vanilla_bf16": "QwenBf", "Qwen3-4B|mech_fp32_l0.01|vanilla": "QwenFp",
          "Qwen3-8B|mech_l0.1|vanilla_bf16": "QwenEight", "Llama-3.1-8B-Instruct|mech_l0.03|vanilla_bf16": "Llama",
          "DeepSeek-R1-Distill-Llama-8B|mech_l0.01|vanilla_bf16": "DeepSeek"}
R2_TEX = {"SmolBf": r"\smol, bf16", "SmolFp": r"\smol, fp32 ($\lambda$ 0.001)", "QwenBf": r"\qwenfour, bf16",
          "QwenFp": r"\qwenfour, fp32 ($\lambda$ 0.01)", "QwenEight": r"\texttt{Qwen3-8B}, bf16",
          "Llama": r"\texttt{Llama-3.1-8B}, bf16", "DeepSeek": r"\texttt{DeepSeek-R1-Distill-Llama-8B}, bf16"}
PT_TOK = {"tteven": "TEven", "ttconst": "TConst", "ttshuf": "TShuffle", "ttattn": "TAttn", "ttequal": "TEqual", "randl_lm0": "RandHeadsL"}
KTOK = {"P1": "POne", "P2": "PTwo", "P2C": "PTwoC"}
NI_MARGIN = -0.02


def run_r2(pn, A, T, fail):
    R, fnum, fsgn, fint, fp, fpct, jload = pn.R, pn.fnum, pn.fsgn, pn.fint, pn.fp, pn.fpct, pn.jload
    src = "ICML-R2/R2_RESULT.json"
    r2 = jload(A / src)
    sec = "ICML R2 (P0-REC): zero-GPU reads, PLAN/ICML-R2-ZERO-GPU-READS.md; " + src
    if r2 is None:
        pn.LOG("ICML R2: R2_RESULT.json absent -> its macros are not registered (the appendix section is not built)")
        return 0
    n0 = len(R.order)
    ci = lambda d, dec=3: f"{fsgn(d['mean'], dec)} [{fsgn(d['lo'], dec)}, {fsgn(d['hi'], dec)}]"
    cio = lambda d, dec=3: f"[{fsgn(d['lo'], dec)}, {fsgn(d['hi'], dec)}]"

    def reg_iv(toks, d, what, mean=None):
        m = d.get("mean", mean)
        if m is not None:
            R.add(toks + ("Mean",), m, fsgn(m), stat=what, src=src, section=sec)
        R.add(toks + ("Lo",), d["lo"], fsgn(d["lo"]), stat=what + " (95% low)", src=src, section=sec)
        R.add(toks + ("Hi",), d["hi"], fsgn(d["hi"]), stat=what + " (95% high)", src=src, section=sec)

    # ---- lambda / precision check (every arm of every contrast, from its config.json)
    lc = r2["lambda_check"]
    for key, d in lc.items():
        for side in ("arm", "ref"):
            for x in d[side]:
                if x["precision"].split(" ")[0] not in ("bf16", "fp32"):   # amendment 1: "bf16 (run name; config purged)"
                    fail(f"R2 lambda check {key} {side}: {x}")
    # ---- section 8: statistics beside every training contrast
    rows_own, rows_ni = [], []
    for key, d in r2["s8_task"].items():
        if d is None or key not in R2_TOK:
            continue
        t = R2_TOK[key]
        for est, et in (("mean_note_f1", "MeanNote"), ("corpus_micro_f1", "Corpus")):
            e = d[est]
            reg_iv(("IcR", "Stat", t, et, "Note"), e, f"{key} task {est}, note bootstrap (seed-averaged per note)")
            for it, itok in (("seed_level", "Seed"), ("two_level", "Two")):
                if e.get(it):
                    reg_iv(("IcR", "Stat", t, et, itok), e[it], f"{key} task {est}, {it}", mean=e["mean"])
        ni = d["ni"]
        cells = []
        for est in ("mean_note_f1", "corpus_micro_f1"):
            for it in ("note", "seed_level", "two_level"):
                x = ni.get(f"{est}|{it}")
                if x is None:
                    cells.append("---"); continue
                ok = x["lower"] > NI_MARGIN
                if ok != x["noninferior"]:
                    fail(f"R2 NI {key} {est} {it}: verdict disagrees with the bound")
                cells.append(fsgn(x["lower"]) + ("" if ok else r"$^{\times}$"))
                ett = "MeanNote" if est == "mean_note_f1" else "Corpus"
                itt = {"note": "Note", "seed_level": "Seed", "two_level": "Two"}[it]
                R.add(("IcR", "Ni", t, ett, itt, "Lower"), x["lower"], fsgn(x["lower"]), stat=f"{key} NI lower bound ({est}, {it})",
                      src=src, section=sec)
        pairs = len(d["pairs"])
        rows_ni.append([R2_TEX[t], str(pairs)] + cells)
    for est, et in (("mean_note_f1", "MeanNote"), ("corpus_micro_f1", "Corpus")):
        for it, itok in (("note", "Note"), ("seed_level", "Seed"), ("two_level", "Two")):
            got = [d["ni"].get(f"{est}|{it}") for k, d in r2["s8_task"].items() if d is not None and k in R2_TOK]
            got = [g for g in got if g is not None]
            R.add(("IcR", "Ni", et, itok, "Pass"), sum(g["noninferior"] for g in got), str(sum(g["noninferior"] for g in got)),
                  stat=f"comparisons non-inferior at -0.02 ({est}, {it})", src=src, section=sec)
            R.add(("IcR", "Ni", et, itok, "Of"), len(got), str(len(got)), stat="comparisons with this interval", src=src, section=sec)
            small = [d["ni"].get(f"{est}|{it}") for k, d in r2["s8_task"].items()
                     if d is not None and k in R2_TOK and k.split("|")[0] in ("SmolLM3-3B", "Qwen3-4B")]
            small = [g for g in small if g is not None]
            R.add(("IcR", "Ni", et, itok, "PassSmall"), sum(g["noninferior"] for g in small), str(sum(g["noninferior"] for g in small)),
                  stat=f"3-4B comparisons non-inferior ({est}, {it})", src=src, section=sec)
            R.add(("IcR", "Ni", et, itok, "OfSmall"), len(small), str(len(small)), stat="3-4B comparisons with this interval", src=src, section=sec)
    T["tab_r2_ni.tex"] = pn.tabular(
        "@{}l c ccc ccc@{}",
        [r" & seed & \multicolumn{3}{c}{mean per-note F1: lower bound} & \multicolumn{3}{c}{corpus \microf: lower bound} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"\mistill{} $-$ \vanillakd{} (matched) & pairs & note & seed & seed $\times$ note & note & seed & seed $\times$ note \\"],
        rows_ni, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="ICML R2 section 8 (scripts/icml_r2/read_r2.py): lower ends of the 95% intervals of MISTILL - CoT-KD (matched precision).\n"
             "note: note bootstrap, seed-averaged per note (10,000 draws); seed: t interval over the seed pairs; seed x note: resample\n"
             "seed pairs, then notes. x = below the -0.02 margin (fixed for MuSiQue-Ans, applied post hoc here).")
    for key, d in r2["s8_own"].items():
        parts = key.split("|")
        S, arm, ref, k = parts
        kt = "KForty" if k == "k40" else "KEight"
        base = f"{S}|{arm}|{ref}"
        if base in R2_TOK:
            t = R2_TOK[base]
        elif arm.startswith("mech_") and arm.endswith("_bf16_l0.1"):
            t = ("Smol" if S.startswith("Smol") else "Qwen") + PT_TOK[arm[len("mech_"):-len("_bf16_l0.1")]]
        elif arm == "cotkd_mcd":
            t = "McdArmOneA"
        elif ref == "cotkd_mcd":
            t = "McdArmOneB"
        else:
            fail(f"R2 own: unknown contrast {key}")
        reg_iv(("IcR", "Stat", t, "Own", kt, "Note"), d, f"{key} own-heads P2C, note-clustered, note bootstrap")
        R.add(("IcR", "Stat", t, "Own", kt, "Higher"), d["higher"], fint(d["higher"]), stat="notes higher", src=src, section=sec)
        if d.get("seed_level"):
            reg_iv(("IcR", "Stat", t, "Own", kt, "Seed"), d["seed_level"], f"{key} seed-level t")
        if d.get("two_level"):
            reg_iv(("IcR", "Stat", t, "Own", kt, "Two"), d["two_level"], f"{key} two-level")
        if k == "k40":
            tex = R2_TEX.get(t, t)
            rows_own.append([tex, ci(d), ci(d["seed_level"]) if d.get("seed_level") else "---",
                             cio(d["two_level"]) if d.get("two_level") else "---"])
    T["tab_r2_own.tex"] = pn.tabular(
        "@{}l ccc@{}",
        [r"Contrast (own-heads \Ptwoc, $k{=}40$) & note bootstrap & seed-level $t$ & seed $\times$ note \\"],
        rows_own, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="ICML R2 section 8: the mean over notes of the note-clustered difference (seed-matched pairs) with three 95% intervals.")
    # ---- section 1: I and I_NULL of each kind's top-16
    for run, rt in (("HD-001", "HDOne"), ("HD-002", "HDTwo")):
        s1 = r2["s1_null"][run]
        for kind in ("P1", "P2", "P2C"):
            x = s1[kind]
            tk = ("IcR", "Null", rt, KTOK[kind])
            R.add(tk + ("NNeg",), x["n_neg"], fint(x["n_neg"]), stat="top-16 heads with mean I_NULL < 0", src=src, section=sec)
            R.add(tk + ("Amp",), x["amp"], fnum(x["amp"], 2), stat="share of the top-16's I_c from subtracting a negative I_NULL", src=src, section=sec)
            R.add(tk + ("Overlap",), x["overlap_raw_top16"], fint(x["overlap_raw_top16"]), stat="top-16 overlap raw I vs I_c", src=src, section=sec)
            R.add(tk + ("Reading",), x["reading"], x["reading"], stat="plan section 1 reading", src=src, section=sec)
    s1 = r2["s1_null"]["HD-001"]
    body = []
    for i in range(16):
        row = [str(i + 1)]
        for kind in ("P1", "P2", "P2C"):
            h = s1[kind]["heads"][i]
            row += [h["head"], fsgn(h["I_kind"], 2), fsgn(h["I_null"], 2), fsgn(h["I_c"], 2)]
        body.append(row)
    T["tab_r2_null.tex"] = pn.tabular(
        "@{}r cccc cccc cccc@{}",
        [r" & \multicolumn{4}{c}{\Pone} & \multicolumn{4}{c}{\Ptwo} & \multicolumn{4}{c}{\Ptwoc} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
         r"rank & head & $I$ & $I_{\textsc{null}}$ & $I_c$ & head & $I$ & $I_{\textsc{null}}$ & $I_c$ & head & $I$ & $I_{\textsc{null}}$ & $I_c$ \\"],
        body, pre=r"\scriptsize\setlength{\tabcolsep}{2.5pt}", wrap=True,
        note="ICML R2 section 1 (HD-001, the 100 characterization notes): each kind's top-16 by I_c = I_kind - I_NULL (nats, mean over notes).")
    # ---- section 2: necessity with a floor, ratio of sums, flips
    body = []
    for run, rt in (("HD-001", "HDOne"), ("HD-002", "HDTwo")):
        s2 = r2["s2_necessity"][run]
        for kind in ("P1", "P2", "P2C"):
            x = s2[kind]
            R.add(("IcR", "Nec", rt, KTOK[kind], "Reading"), x["reading"], x["reading"], stat="plan section 2 reading", src=src, section=sec)
            for k in ("3", "8", "16", "40", "100"):
                kt = "K" + pn.words(int(k))
                row = x[k]
                for cfg in ("global", "random", "bottom"):
                    c = row[cfg]
                    tk = ("IcR", "Nec", rt, KTOK[kind], kt, cfg.capitalize())
                    R.add(tk + ("Floor",), c["floored_median"], fsgn(c["floored_median"], 2), stat="floored necessity, median over notes", src=src, section=sec)
                    R.add(tk + ("Ros",), c["ratio_of_sums_median"], fsgn(c["ratio_of_sums_median"], 2), stat="per-note ratio of sums, median", src=src, section=sec)
                    R.add(tk + ("Flip",), c["flip_pooled"], fpct(c["flip_pooled"]), stat="share of events with clean > 0 flipped", src=src, section=sec)
                for est, et in (("fl", "Floor"), ("rs", "Ros")):
                    w = row[f"global_gt_random_{est}"]
                    R.add(("IcR", "Nec", rt, KTOK[kind], kt, "Wins", et), w["wins"], fint(w["wins"]), stat="notes global > random", src=src, section=sec)
                    R.add(("IcR", "Nec", rt, KTOK[kind], kt, "WinsN", et), w["n"], fint(w["n"]), stat="notes", src=src, section=sec)
                if run == "HD-001" and k in ("8", "40"):
                    body.append([KTOK[kind].replace("POne", r"\Pone").replace("PTwoC", r"\Ptwoc").replace("PTwo", r"\Ptwo"), k]
                                + [fsgn(row[c]["floored_median"], 2) for c in ("global", "random", "bottom")]
                                + [fsgn(row[c]["ratio_of_sums_median"], 2) for c in ("global", "random", "bottom")]
                                + [fpct(row["global"]["flip_pooled"]), fpct(row["random"]["flip_pooled"]),
                                   f"{row['global_gt_random_fl']['wins']}/{row['global_gt_random_fl']['n']}"])
    T["tab_r2_nec.tex"] = pn.tabular(
        "@{}l c ccc ccc cc c@{}",
        [r" & & \multicolumn{3}{c}{floored} & \multicolumn{3}{c}{ratio of sums} & \multicolumn{2}{c}{flipped} & global $>$ \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"kind & $k$ & global & random & bottom & global & random & bottom & global & random & random (notes) \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{3pt}", wrap=True,
        note="ICML R2 section 2 (HD-001): necessity per event (clean - ablated) / max(|clean|, 1 nat), mean per note, median over notes;\n"
             "per-note ratio of sums; share of events with a positive clean margin that the ablation flips (pooled).")
    # ---- section 3: donor kinds
    s3 = r2["s3_donor"]
    for run, rt in (("HD-001", "HDOne"), ("HD-002", "HDTwo")):
        x = s3[run]
        c = x["counts"]
        for a_, b_ in (("P2C", "P2"), ("P2C", "P2C"), ("P2", "P2C"), ("P2", "P2")):
            v = c.get(f"{a_}<-{b_}", 0)
            R.add(("IcR", "Donor", rt, KTOK[a_], "From", KTOK[b_]), v, fint(v), stat=f"usable {a_} knock-in events with a {b_} donor", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "SameKind"), x["samekind_global_median"], fnum(x["samekind_global_median"]), stat="P2C k40 global recovery, P2C donors only (median over notes)", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "SameKindRand"), x["samekind_random_median"], fnum(x["samekind_random_median"]), stat="the same, random-40", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "Stored"), x["stored_global_median"], fnum(x["stored_global_median"]), stat="stored P2C k40 global (both donor kinds)", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "Wins"), x["wins"], fint(x["wins"]), stat="notes global > random (P2C donors)", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "WinsN"), x["n"], fint(x["n"]), stat="notes", src=src, section=sec)
        R.add(("IcR", "Donor", rt, "Within"), "yes" if x["within_0_10"] else "no", "yes" if x["within_0_10"] else "no", stat="within 0.10 of the stored value", src=src, section=sec)
    donor_keep = []
    for key, t in R2_TOK.items():
        if key not in s3:
            continue
        x = s3[key]
        reg_iv(("IcR", "Donor", t, "SameKind"), x["samekind"], f"{key} P2C k40, P2C donors only, note-clustered")
        st_ = r2["s8_own"].get(f"{key}|k40")
        det = lambda d: (d["lo"] > 0) - (d["hi"] < 0)
        keeps = st_ is not None and (x["samekind"]["mean"] > 0) == (st_["mean"] > 0) and det(x["samekind"]) == det(st_)
        donor_keep.append(keeps)
        R.add(("IcR", "Donor", t, "Keeps"), "yes" if keeps else "no", "yes" if keeps else "no",
              stat="same sign and detection as the stored (both donor kinds) contrast", src=src, section=sec)
        tot = defaultdict_sum(x["counts"])
        for a_, b_ in (("P2C", "P2"), ("P2C", "P2C")):
            v = tot.get(f"{a_}<-{b_}", 0)
            R.add(("IcR", "Donor", t, KTOK[a_], "From", KTOK[b_]), v, fint(v), stat=f"usable {a_} events with a {b_} donor, summed over the contrast's cells", src=src, section=sec)
    hd_ok = all(s3[r]["within_0_10"] and s3[r]["wins"] * 2 > s3[r]["n"] and s3[r]["p"] < 0.05 for r in ("HD-001", "HD-002"))
    rd = "holds" if (hd_ok and donor_keep and all(donor_keep)) else "fails"
    R.add(("IcR", "Donor", "Reading"), rd, rd, stat="plan section 3 reading (within 0.10, global > random, every contrast keeps sign and detection)",
          src=src, section=sec)
    R.add(("IcR", "Donor", "KeepsN"), sum(donor_keep), fint(sum(donor_keep)), stat="contrasts that keep sign and detection", src=src, section=sec)
    R.add(("IcR", "Donor", "KeepsOf"), len(donor_keep), fint(len(donor_keep)), stat="contrasts", src=src, section=sec)
    # ---- section 4: common events
    rows = []
    for key, x in r2["s4_common"].items():
        base, k = key.rsplit("|", 1)
        t = R2_TOK[base]; kt = "KForty" if k == "k40" else "KEight"
        reg_iv(("IcR", "Common", t, kt), x["common"], f"{key} M4 on events usable in both arms, note-clustered")
        R.add(("IcR", "Common", t, kt, "Robust"), "yes" if x["robust"] else "no", "yes" if x["robust"] else "no", stat="sign and detection as stored", src=src, section=sec)
        R.add(("IcR", "Common", t, kt, "Excluded"), x["notes_excluded"], fint(x["notes_excluded"]), stat="notes excluded (events differ)", src=src, section=sec)
        rows.append([R2_TEX[t], k.replace("k", "$k{=}") + "$", ci(x["stored"]), ci(x["common"]), "yes" if x["robust"] else "no"])
    T["tab_r2_common.tex"] = pn.tabular(
        "@{}l c c c c@{}", [r"\mistill{} $-$ \vanillakd{} (\Ptwoc) & & per-arm gate (as reported) & common events & same reading \\"],
        rows, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="ICML R2 section 4: note-clustered mean [95%] over the seed pairs; common = events usable (range > 1 nat) in both arms.")
    # ---- section 6: off-shortlist predictions
    s6 = r2["s6_offshortlist"]
    tot_pred = sum(v["pred"] for v in s6.values()); tot_off = sum(v["off"] for v in s6.values()); tot_ok = sum(v["off_gold"] for v in s6.values())
    R.add(("IcR", "Off", "Pred"), tot_pred, fint(tot_pred), stat="predicted codes, every arm and seed", src=src, section=sec)
    R.add(("IcR", "Off", "Off"), tot_off, fint(tot_off), stat="of them off the note's shortlist", src=src, section=sec)
    R.add(("IcR", "Off", "OffGold"), tot_ok, fint(tot_ok), stat="off-shortlist predictions that are gold", src=src, section=sec)
    R.add(("IcR", "Off", "Runs"), len(s6), fint(len(s6)), stat="test evaluations audited", src=src, section=sec)
    md = max(s6.values(), key=lambda v: abs(v["delta"]))
    R.add(("IcR", "Off", "MaxDelta"), md["delta"], fsgn(md["delta"]), stat="largest micro-F1 change when off-shortlist predictions are dropped", src=src, section=sec)
    R.add(("IcR", "Off", "MaxShare"), max(v["off"] / v["pred"] if v["pred"] else 0 for v in s6.values()),
          fpct(max(v["off"] / v["pred"] if v["pred"] else 0 for v in s6.values()), 1), stat="largest per-run share of off-shortlist predictions", src=src, section=sec)
    # ---- section 7: collision
    for i, (path, x) in enumerate(sorted(r2["s7_collision"].items())):
        tok = "Tgt" + pn.words(i)
        for f_, t_ in (("p2_rows", "Rows"), ("rows_in_groups", "GroupRows"), ("groups", "Groups"), ("unused", "Unused")):
            R.add(("IcR", "Key", tok, t_), x[f_], fint(x[f_]), stat=f"{f_} in {path}", src=src, section=sec)
        R.add(("IcR", "Key", tok, "Share"), x["unused_share"], fpct(x["unused_share"], 1), stat="unused share of P2-phase rows", src=src, section=sec)
        R.add(("IcR", "Key", tok, "SizeMax"), x["size_max"], fint(x["size_max"]), stat="largest group", src=src, section=sec)
    R.add(("IcR", "Key", "Dirs"), len(r2["s7_collision"]), fint(len(r2["s7_collision"])), stat="target directories used by the headline arms", src=src, section=sec)
    # ---- F: cross-fit feasibility
    for kind in ("P1", "P2", "P2C"):
        for k in ("3", "8", "16", "40"):
            x = r2["sF_crossfit"][kind][k]
            tk = ("IcR", "Xfit", KTOK[kind], "K" + pn.words(int(k)))
            R.add(tk + ("Same",), x["share_identical"], fpct(x["share_identical"]), stat="half-splits whose top-k equals the global top-k", src=src, section=sec)
            R.add(tk + ("Diff",), x["mean_heads_differing"], fnum(x["mean_heads_differing"], 1), stat="mean heads differing", src=src, section=sec)
    # ---- section 5: parameter-update audit
    pa = jload(A / "ICML-R2/PARAM_AUDIT.json")
    if pa is not None:
        srcp = "ICML-R2/PARAM_AUDIT.json"
        for S, st in (("SmolLM3-3B", "Smol"), ("Qwen3-4B", "Qwen")):
            for arm, at in (("cot_bf16", "CotBf"), ("mistill_bf16", "MisBf"), ("cot_fp32", "CotFp"), ("mistill_fp32", "MisFp")):
                v = pa[S]["attn_mlp_changed"][arm]
                R.add(("IcR", "Param", st, at, "Changed"), v, fpct(v, 1), stat="share of attention + MLP bf16 elements changed by training", src=srcp, section=sec)
                g = pa[S][arm]["groups"]
                ru = (sum(g[x]["rel_update"] * g[x]["n"] for x in g if x.startswith("attn_") or x == "mlp")
                      / sum(g[x]["n"] for x in g if x.startswith("attn_") or x == "mlp"))
                R.add(("IcR", "Param", st, at, "RelUpdate"), ru, f"{ru:.2e}", stat="element-weighted mean of per-group relative update norms (attention + MLP)", src=srcp, section=sec)
        R.add(("IcR", "Param", "Reading"), pa["reading"], pa["reading"], stat="plan section 5 reading", src=srcp, section=sec)
    return len(R.order) - n0


def defaultdict_sum(dd):
    out = {}
    for v in dd.values():
        for k, n in v.items():
            out[k] = out.get(k, 0) + n
    return out


# ==================================================================== DT-012 A1: the fp32 SmolLM3-3B lambda selection, disclosed
def run_sel_smol(pn, A, out, fail):
    """scripts/select_lambda.py (W1.2's pre-registered rule) over the five seed-0 validation cells of fp32 SmolLM3-3B MISTILL
    (PLAN/DT-012-CONTROLS.md §2.1, amendment A1), and the same rule over the four pre-extension cells (re-derived here:
    highest val micro-F1, ties within 0.004 by M1 P2C, then the smaller lambda). Both picks must equal the record (0.001
    and 0.003)."""
    import json, subprocess, sys
    R, fnum = pn.R, pn.fnum
    sec = "ICML R2: fp32 SmolLM3-3B lambda selection (DT-012 A1; select_lambda.py over DT-001/eval)"
    js = Path(out) / "select_lambda_smol_fp32.json"
    pn.run_cmd([sys.executable, pn.SCRIPTS / "select_lambda.py", "--eval-dir", A / "DT-001/eval", "--family", "mech_fp32",
                "--student", "SmolLM3-3B", "--json", js], "select_lambda_smol_fp32.log", Path(out))
    j = json.loads(js.read_text())
    cells = {float(k): v for k, v in j["cells"].items()}
    if sorted(cells) != [0.001, 0.003, 0.01, 0.03, 0.1] or j["n_val_notes"] != 100:
        fail(f"SmolLM3 fp32 selection: cells {sorted(cells)}, n {j['n_val_notes']}")

    def pick(cs):
        best = max(v["micro_f1"] for v in cs.values())
        tied = {k: v for k, v in cs.items() if best - v["micro_f1"] <= 0.004}
        return max(tied, key=lambda k: (tied[k]["p2c"], -k)), sorted(tied)
    p5, t5 = pick(cells)
    p4, t4 = pick({k: v for k, v in cells.items() if k != 0.001})
    if abs(p5 - j["pick"]) > 1e-12 or p5 != 0.001 or p4 != 0.003:
        fail(f"SmolLM3 fp32 selection: picks {p5} / {p4} (select_lambda {j['pick']}), the record says 0.001 / 0.003")
    names = {0.001: "LPointZeroZeroOne", 0.003: "LPointZeroZeroThree", 0.01: "LPointZeroOne", 0.03: "LPointZeroThree", 0.1: "LPointOne"}
    for k, v in cells.items():
        t = ("IcSelSmol", names[k])
        R.add(t + ("ValMicroF",), v["micro_f1"], fnum(v["micro_f1"]), stat="val micro-F1 (100 notes, seed 0)", src=str(js.name), section=sec)
        R.add(t + ("ValMicroFFour",), v["micro_f1"], f"{v['micro_f1']:.4f}", stat="the same, 4 decimals", src=str(js.name), section=sec)
        R.add(t + ("MOnePTwoC",), v["p2c"], fnum(v["p2c"]), stat="val M1 P2C fraction positive", src=str(js.name), section=sec)
        R.add(t + ("MOnePTwoCFour",), v["p2c"], f"{v['p2c']:.4f}", stat="the same, 4 decimals", src=str(js.name), section=sec)
    R.add(("IcSelSmol", "Pick"), p5, f"{p5:g}", stat="selected over the five cells", src=str(js.name), section=sec)
    R.add(("IcSelSmol", "PickPre"), p4, f"{p4:g}", stat="selected over the four pre-extension cells", src=str(js.name), section=sec)
    R.add(("IcSelSmol", "Tied"), len(t5), str(len(t5)), stat="cells within the 0.004 band (five cells)", src=str(js.name), section=sec)
    R.add(("IcSelSmol", "TiedPre"), len(t4), str(len(t4)), stat="cells within the band (four cells)", src=str(js.name), section=sec)
