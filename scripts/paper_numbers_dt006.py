#!/usr/bin/env python3
r"""The paper's numbers for DT-006's zero-shot transfer of the installed mechanism (ICLR 2027 discussion revision): the locked
MIMIC-trained students, evaluated without further training, on CodiEsp-D (Spanish clinical case reports: the development batch b1
and the 100 fresh `conf` documents), on the organisers' English machine translation of `conf`, for the SmolLM3-3B students on the
same batches, and for the clinical Qwen3-4B students at MuSiQue-Ans answer events. Called by paper_numbers.main() after
paper_numbers_dt005; never run on its own. Macro family \NZs...; tables tab_zs.tex (the contrasts) and tab_zs_levels.tex (the
per-arm levels behind them), both at the normal table font without shrinking.

What is in the paper (the author's decision 2026-11-01): the positive reads only; every other pre-registered read of the programme
stays in the repository (mistill PLAN/DT-006-CODIESP.md). A guard enforces the selection: each setting below must have its PRIMARY
contrast (MISTILL - CoT-KD) with the input-bootstrap interval above zero, or the run fails loudly.

Completeness checks, independent of every outcome (none looks at a sign): each file was read at the expected k on the expected batch
(the knock-in tag, or the causal file and root); every reported contrast has a non-empty support and finite statistics; the
Qwen3-4B contrasts carry all three seed pairs (seeds 0, 1, 2; for xtask_read.py the intended arm pairs, none dropped); the
SmolLM3-3B contrasts carry exactly the intended arm sets, none missing; every arm whose level is reported is present. The frozen
readers drop a missing arm or pair without failing, so a result reported here as three-pair is checked here.

No statistic is re-implemented: every value is read from the frozen readers' JSON -- scripts/dt006/codiesp_transfer_read.py (the
CodiEsp Qwen3-4B reads, its `mech` block) and scripts/dt006/xtask_read.py (the English, SmolLM3 and MuSiQue reads), both
pre-registered in PLAN §6 / §6b / §6c before any output. Statistic: own-heads recovery at k (per event (m_patched - m_corrupt) /
(m_all - m_corrupt), events with a range of at least 1 nat, the mean over a document's evaluable events); seed-paired contrasts
average the per-document differences over the seed pairs; the SmolLM3 contrasts are unpaired (the mean over the three MISTILL
seeds minus the mean over the comparison runs, per document); the mean over documents with a 10,000-draw percentile bootstrap over
documents (seed 0), the median, the exact two-sided sign test. Levels are each arm's median over its own evaluable documents;
differences use the documents evaluable in every arm of that comparison (n, reported per comparison).

Self-checks: the b1 bf16 / RandHeads contrasts of TRANSFER_RESULT.json equal those of TRANSFER_RESULT_b1_k40_fp32.json, and those
of TRANSFER_RESULT_b1_k8.json equal TRANSFER_RESULT_b1_k8_fp32.json's (the same knock-in files read twice); the batch sizes equal
the manifests'.

Sources (under artifacts/DT-006/codiesp/ unless noted):
  TRANSFER_RESULT.json, TRANSFER_RESULT_b1_k8.json             b1 (80 documents), k = 40 / 8
  TRANSFER_RESULT_conf_k40.json, TRANSFER_RESULT_conf_k8.json   conf (100 fresh documents), k = 40 / 8
  XTASK_conf_en.json, XTASK_conf_en_k8.json                     the English machine translation of conf, k = 40 / 8
  XTASK_smol_b1.json, XTASK_smol_conf.json                      SmolLM3-3B students, k = 40
  XTASK_musique.json                                            clinical Qwen3-4B students, MuSiQue-Ans mq_rank answer events, k = 40
  data/codiesp/screen/{b0,b1,conf,conf_en}/manifest.jsonl, data/musique/mq_rank/manifest.jsonl   batch sizes
"""
from __future__ import annotations

import math
from pathlib import Path

# token, file, reader ('tr' = codiesp_transfer_read.py's mech block, 'xt' = xtask_read.py), k, label (two table lines), and the batch
# the read must be of: the knock-in tag for 'tr' (TRANSFER_RESULT.json, the §6 read, predates the tag: b1 by construction), the
# (root suffix, causal file) for 'xt'
QWEN = (("Bone", "TRANSFER_RESULT.json", "tr", 40, (r"CodiEsp-D b1", ""), "b1"),
        ("Conf", "TRANSFER_RESULT_conf_k40.json", "tr", 40, (r"CodiEsp-D conf", r"(fresh)"), "conf"),
        ("En", "XTASK_conf_en.json", "xt", 40, (r"conf, English", r"machine translation"), ("DT-006/codiesp/transfer", "CAUSAL-conf_en_P2C.json")),
        ("BoneKeight", "TRANSFER_RESULT_b1_k8.json", "tr", 8, (r"CodiEsp-D b1", ""), "b1"),
        ("ConfKeight", "TRANSFER_RESULT_conf_k8.json", "tr", 8, (r"CodiEsp-D conf", r"(fresh)"), "conf"),
        ("EnKeight", "XTASK_conf_en_k8.json", "xt", 8, (r"conf, English", r"machine translation"), ("DT-006/codiesp/transfer", "CAUSAL-conf_en_P2C.json")),
        ("Mq", "XTASK_musique.json", "xt", 40, (r"MuSiQue-Ans", r"answer events"), ("DT-006/xtask/musique", "CAUSAL-assess_P2.json")))
QCON = (("Mc", "bf16_mistill_minus_cotkd", "bf16 MISTILL - bf16 CoT-KD (three seed pairs)", "CotKd"),
        ("Mr", "mistill_minus_randheads", "bf16 MISTILL - matched-selection RandHeads (pool 0 at its selected lambda; three seed pairs)", "RandHeads"))
QARMS = (("Mistill", "Qwen3-4B__mech__s{}"), ("CotKd", "Qwen3-4B__vanilla_bf16__s{}"), ("RandHeads", "Qwen3-4B__mech_randheads_pool0_l0.3__s{}"))
SMOL = (("SmolBone", "XTASK_smol_b1.json", (r"CodiEsp-D b1", ""), "CAUSAL-b1_P2C.json"),
        ("SmolConf", "XTASK_smol_conf.json", (r"CodiEsp-D conf", r"(fresh)"), "CAUSAL-conf_P2C.json"))
SCON = (("Mc", "smol_mistill_minus_bf16_cotkd", "SmolLM3-3B MISTILL (mean of three seeds) - bf16 CoT-KD s0, unpaired", "CotKd"),
        ("Mf", "smol_mistill_minus_fp32_cotkd", "SmolLM3-3B MISTILL - fp32 CoT-KD (mean of s0, s1), unpaired", "CotKdFp"),
        ("Mr", "smol_mistill_minus_randheads", "SmolLM3-3B MISTILL - RandHeads (s0), unpaired", "RandHeads"))
SARMS = (("Mistill", ["SmolLM3-3B__mech__s0", "SmolLM3-3B__mech__s1", "SmolLM3-3B__mech__s2"]), ("CotKd", ["SmolLM3-3B__vanilla_bf16__s0"]),
         ("CotKdFp", ["SmolLM3-3B__vanilla__s0", "SmolLM3-3B__vanilla__s1"]), ("RandHeads", ["SmolLM3-3B__mech_randheads_t1__s0"]))
SEEDS = (0, 1, 2)


def finite(*v):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def check_contrast(tag, c, *, pairs=None, a=None, b=None):
    """Outcome-independent completeness of one reported contrast: a non-empty support, finite statistics, and the intended design --
    seeds 0, 1, 2 (and, from xtask_read.py, exactly the intended arm pairs, none dropped) when `pairs` is given, exactly the intended
    arm sets with none missing when `a` / `b` are. Never looks at a sign."""
    if not c or not c.get("n_inputs"):
        raise RuntimeError(f"ZS {tag}: the contrast is absent or has an empty support")
    ci = c.get("ci95") or [None, None]
    if not finite(c.get("mean"), c.get("median"), *ci):
        raise RuntimeError(f"ZS {tag}: a non-finite statistic (mean {c.get('mean')}, median {c.get('median')}, ci95 {ci})")
    if pairs is not None:
        if c.get("seeds") != list(SEEDS):
            raise RuntimeError(f"ZS {tag}: seed pairs {c.get('seeds')}, expected all three {list(SEEDS)}")
        if "pairs" in c and ([list(p) for p in c["pairs"]] != [list(p) for p in pairs] or c.get("dropped_pairs")):
            raise RuntimeError(f"ZS {tag}: pairs {c['pairs']} (dropped {c.get('dropped_pairs')}), expected {pairs}")
    if a is not None:
        if c.get("paired") is not False or c.get("a") != a or c.get("b") != b or c.get("missing"):
            raise RuntimeError(f"ZS {tag}: arm sets {c.get('a')} vs {c.get('b')} (missing {c.get('missing')}), expected {a} vs {b}")


def run(pn, A: Path, out: Path, T: dict, F: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, jload = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.jload
    sec = "App. ZS (DT-006): zero-shot transfer of the installed mechanism (CodiEsp-D, its English machine translation, SmolLM3-3B, MuSiQue-Ans); artifacts/DT-006/codiesp/"
    Z = A / "DT-006" / "codiesp"
    DATA = A.parent / "data"

    def nman(p):
        return sum(1 for l in p.read_text().splitlines() if l.strip()) if p.exists() else None

    # ------------------------------------------------------------------ batch sizes, from the manifests
    for tok, rel, what in (("DocsBzero", "codiesp/screen/b0/manifest.jsonl", "CodiEsp-D b0 documents (each student's own-heads ranking)"),
                           ("DocsBone", "codiesp/screen/b1/manifest.jsonl", "CodiEsp-D b1 documents (knock-in)"),
                           ("DocsConf", "codiesp/screen/conf/manifest.jsonl", "CodiEsp-D conf documents (fresh knock-in batch)"),
                           ("DocsEn", "codiesp/screen/conf_en/manifest.jsonl", "conf documents in the organisers' English machine translation"),
                           ("MqQuestions", "musique/mq_rank/manifest.jsonl", "MuSiQue-Ans mq_rank questions")):
        n = nman(DATA / rel)
        R.add(("Zs", tok), n, fint(n) if n is not None else None, stat=what, src=f"data/{rel}", desc=what, section=sec)

    def contrast(P, c, what, src):
        if not c or not c.get("n_inputs"):
            for x in ("Mean", "Lo", "Hi", "Median", "Above", "Below", "N", "SignP"):
                R.add(P + (x,), None, desc=f"{what} {x}", section=sec)
            return
        s = c.get("sign", {}) or {}
        R.add(P + ("Mean",), c["mean"], fsgn(c["mean"]), stat=f"{what}: mean over documents of the per-document difference", src=src, section=sec)
        R.add(P + ("Lo",), c["ci95"][0], fsgn(c["ci95"][0]), stat="95 % percentile bootstrap over documents (10,000 draws, seed 0), low", src=src, section=sec)
        R.add(P + ("Hi",), c["ci95"][1], fsgn(c["ci95"][1]), stat="the same, high", src=src, section=sec)
        R.add(P + ("Median",), c["median"], fsgn(c["median"]), stat="median over documents of the per-document difference", src=src, section=sec)
        R.add(P + ("Above",), s.get("pos"), fint(s["pos"]) if s.get("pos") is not None else None, stat="documents with a positive difference", src=src, section=sec)
        R.add(P + ("Below",), s.get("neg"), fint(s["neg"]) if s.get("neg") is not None else None, stat="documents with a negative difference", src=src, section=sec)
        R.add(P + ("N",), c["n_inputs"], fint(c["n_inputs"]), stat="documents on the common support (evaluable in every arm used)", src=src, section=sec)
        R.add(P + ("SignP",), s.get("p_two_sided"), fp(s.get("p_two_sided")) if s.get("p_two_sided") is not None else None,
              stat="exact two-sided sign test (zeros dropped)", src=src, section=sec)

    def levels(P, meds, tok):
        """the seed medians of one arm family: Lo / Hi over seeds (one value when the family is a single run)."""
        v = [x for x in meds if x is not None]
        if not v:
            R.add(P + ("Med", tok), None, desc=f"{tok} median", section=sec); return
        if len(v) == 1:
            R.add(P + ("Med", tok), v[0], fnum(v[0], 2), stat=f"{tok}: the run's median over documents of its own-heads recovery", src="", section=sec)
        else:
            lo, hi = fnum(min(v), 2), fnum(max(v), 2)
            R.add(P + ("Med", tok, "Lo"), min(v), lo, stat=f"{tok}: lowest per-seed median over documents", src="", section=sec)
            R.add(P + ("Med", tok, "Hi"), max(v), hi, stat=f"{tok}: highest per-seed median over documents", src="", section=sec)
            R.add(P + ("Med", tok, "Range"), min(v), lo if lo == hi else f"{lo}--{hi}",
                  stat=f"{tok}: the per-seed medians as a range (one value when both ends round alike)", src="", section=sec)

    def guard(tag, c):
        if not c or not c.get("ci95") or not c["ci95"][0] > 0:
            raise RuntimeError(f"ZS {tag}: the primary contrast's interval is not above zero ({c.get('ci95') if c else None}) -- "
                               "only the positive reads enter the paper (the author's decision 2026-11-01)")

    def need_arms(tag, arms, names):
        miss = [n for n in names if not (arms.get(n) or {}).get("n_inputs") or not finite((arms.get(n) or {}).get("median"))]
        if miss:
            raise RuntimeError(f"ZS {tag}: arms absent or empty: {miss}")

    # ------------------------------------------------------------------ the Qwen3-4B students: CodiEsp-D, English, MuSiQue-Ans
    rows = []
    qnames = [pat.format(s) for _, pat in QARMS for s in SEEDS] + ["base-Qwen3-4B"]
    for tok, fname, kind, k, label, batch in QWEN:
        j = jload(Z / fname)
        if j is None:
            raise RuntimeError(f"ZS {tok}: {fname} absent or unreadable")
        blk = j.get("mech", {}) if kind == "tr" else j
        src = (f"DT-006/codiesp/{fname} (" + ("codiesp_transfer_read.py --mech" if kind == "tr" else "xtask_read.py") + f", k = {k})")
        if blk.get("k") != k:
            raise RuntimeError(f"ZS {tok}: {fname} was read at k = {blk.get('k')}, expected {k}")
        if kind == "tr" and j.get("causal_tag", "b1") != batch:
            raise RuntimeError(f"ZS {tok}: {fname} is the knock-in batch {j.get('causal_tag')}, expected {batch}")
        if kind == "xt" and (j.get("causal_file") != batch[1] or not str(j.get("root", "")).rstrip("/").endswith(batch[0])):
            raise RuntimeError(f"ZS {tok}: {fname} read {j.get('root')}/{j.get('causal_file')}, expected .../{batch[0]}/{batch[1]}")
        cons, arms = blk.get("contrasts", {}), blk.get("arms", {})
        guard(tok, cons.get("bf16_mistill_minus_cotkd"))
        mist = [QARMS[0][1].format(s) for s in SEEDS]
        for ctok, g, what, other in QCON:
            comp = [dict(QARMS)[other].format(s) for s in SEEDS]
            check_contrast(f"{tok} {g}", cons.get(g), pairs=list(zip(mist, comp)))
            contrast(("Zs", tok, ctok), cons.get(g), what, src)
        need_arms(tok, arms, qnames)
        for atok, pat in QARMS:
            levels(("Zs", tok), [(arms.get(pat.format(s)) or {}).get("median") for s in SEEDS], atok)
        levels(("Zs", tok), [(arms.get("base-Qwen3-4B") or {}).get("median")], "Base")
        rows.append((tok, k, label, "qwen"))
        LOG(f"ZS {tok}: MISTILL - CoT-KD {cons.get('bf16_mistill_minus_cotkd', {}).get('mean')} {cons.get('bf16_mistill_minus_cotkd', {}).get('ci95')}")

    # ------------------------------------------------------------------ the SmolLM3-3B students (unpaired by design)
    snames = [n for _, names in SARMS for n in names] + ["base-SmolLM3-3B"]
    for tok, fname, label, cf in SMOL:
        j = jload(Z / fname)
        if j is None:
            raise RuntimeError(f"ZS {tok}: {fname} absent or unreadable")
        if j.get("k") != 40:
            raise RuntimeError(f"ZS {tok}: {fname} was read at k = {j.get('k')}, expected 40")
        if j.get("causal_file") != cf or not str(j.get("root", "")).rstrip("/").endswith("DT-006/codiesp/transfer"):
            raise RuntimeError(f"ZS {tok}: {fname} read {j.get('root')}/{j.get('causal_file')}, expected .../DT-006/codiesp/transfer/{cf}")
        src = f"DT-006/codiesp/{fname} (xtask_read.py, groups/smol.json, unpaired, k = 40)"
        cons, arms = j.get("contrasts", {}), j.get("arms", {})
        guard(tok, cons.get("smol_mistill_minus_bf16_cotkd"))
        for ctok, g, what, other in SCON:
            check_contrast(f"{tok} {g}", cons.get(g), a=dict(SARMS)["Mistill"], b=dict(SARMS)[other])
            contrast(("Zs", tok, ctok), cons.get(g), what, src)
        need_arms(tok, arms, snames)
        for atok, names in SARMS:
            levels(("Zs", tok), [(arms.get(n) or {}).get("median") for n in names], atok)
        levels(("Zs", tok), [(arms.get("base-SmolLM3-3B") or {}).get("median")], "Base")
        rows.append((tok, 40, label, "smol"))

    # ------------------------------------------------------------------ self-checks
    for a, b in (("TRANSFER_RESULT.json", "TRANSFER_RESULT_b1_k40_fp32.json"), ("TRANSFER_RESULT_b1_k8.json", "TRANSFER_RESULT_b1_k8_fp32.json")):
        ja, jb = jload(Z / a), jload(Z / b)
        if ja is None or jb is None:
            LOG(f"self-check ZS skipped: {a} or {b} absent"); continue
        for g in ("bf16_mistill_minus_cotkd", "mistill_minus_randheads"):
            ca, cb = ja["mech"]["contrasts"].get(g), jb["mech"]["contrasts"].get(g)
            if ca != cb:
                raise RuntimeError(f"ZS self-check: {g} differs between {a} and {b} (the same knock-in files read twice)")
        LOG(f"self-check ZS: {a} == {b} on the bf16 and RandHeads contrasts")
    for tok, rel in (("Bone", "codiesp/screen/b1/manifest.jsonl"), ("Conf", "codiesp/screen/conf/manifest.jsonl")):
        n = nman(DATA / rel); j = jload(Z / ("TRANSFER_RESULT.json" if tok == "Bone" else "TRANSFER_RESULT_conf_k40.json")) or {}
        sup = (j.get("mech", {}).get("contrasts", {}).get("bf16_mistill_minus_cotkd") or {}).get("n_inputs")
        if n is not None and sup is not None and sup > n:
            raise RuntimeError(f"ZS self-check: {tok} support {sup} exceeds the batch's {n} documents")

    # ------------------------------------------------------------------ the tables: the contrasts, and the per-arm levels behind them
    m = lambda toks: r"\N" + "".join(toks)                                # noqa: E731
    pci = lambda P: r"\pci{%s}{%s}{%s}" % (m(P + ("Mean",)), m(P + ("Lo",)), m(P + ("Hi",)))   # noqa: E731
    lab = lambda l: (r"\genwrapl{%s}{%s}" % l) if l[1] else l[0]        # noqa: E731
    def lev(P, tok, single=False):
        return m(P + ("Med", tok)) if single else m(P + ("Med", tok, "Range"))
    pre = (r"\providecommand{\genwrapl}[2]{\begin{tabular}[t]{@{}l@{}}#1\\#2\end{tabular}}" + "\n" + r"\small\setlength{\tabcolsep}{5pt}")
    con = [("panel", r"\qwenfour{} students: three seeds per arm, seed-paired", 7)]
    lv = [("panel", r"\qwenfour{} students: ranges over the three seeds", 6)]
    last_k = None
    for tok, k, label, fam in rows:
        if fam != "qwen":
            continue
        if last_k is not None and k != last_k:
            con.append("mid"); lv.append("mid")
        last_k = k
        P = ("Zs", tok)
        con.append([lab(label), str(k), m(P + ("Mc", "N")), pci(P + ("Mc",)), f"{m(P + ('Mc', 'Above'))}{{}} / {m(P + ('Mc', 'Below'))}",
                    m(P + ("Mr", "N")), pci(P + ("Mr",))])
        lv.append([lab(label), str(k), lev(P, "Mistill"), lev(P, "CotKd"), lev(P, "RandHeads"), lev(P, "Base", True)])
    con += ["mid", ("panel", r"\smol{} students: \mistill{} three seeds; \vanillakd{}, \randheads{} one run each; unpaired", 7)]
    lv += ["mid", ("panel", r"\smol{} students: \mistill{} range over three seeds; others one run", 6)]
    for tok, k, label, fam in rows:
        if fam != "smol":
            continue
        P = ("Zs", tok)
        con.append([lab(label), str(k), m(P + ("Mc", "N")), pci(P + ("Mc",)), f"{m(P + ('Mc', 'Above'))}{{}} / {m(P + ('Mc', 'Below'))}",
                    m(P + ("Mr", "N")), pci(P + ("Mr",))])
        lv.append([lab(label), str(k), lev(P, "Mistill"), lev(P, "CotKd", True), lev(P, "RandHeads", True), lev(P, "Base", True)])
    hc = [r" & & \multicolumn{3}{c}{\mistill{} $-$ \vanillakd{}} & \multicolumn{2}{c}{\mistill{} $-$ \randheads{}} \\",
          r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
          r"setting & $k$ & $n$ & mean [95\% CI] & docs $+$\,/\,$-$ & $n$ & mean [95\% CI] \\"]
    hl = [r" & & \multicolumn{4}{c}{own top-$k$ recovery, median over each arm's documents} \\", r"\cmidrule(l){3-6}",
          r"setting & $k$ & \mistill{} & \vanillakd{} & \randheads{} & untrained \\"]
    T["tab_zs.tex"] = pn.tabular("@{}l c r c c r c@{}", hc, con, pre=pre,
                                 note="DT-006 zero-shot transfer, the contrasts: TRANSFER_RESULT*.json (codiesp_transfer_read.py) and XTASK_*.json (xtask_read.py); "
                                      "means over documents with 95 % bootstraps over documents, n = the comparison's common support")
    T["tab_zs_levels.tex"] = pn.tabular("@{}l c c c c c@{}", hl, lv, pre=pre,
                                        note="DT-006 zero-shot transfer, the per-arm levels: each arm's median over its own evaluable documents; seed ranges")
    LOG(f"ZS: {len(rows)} settings complete (seed pairs, arm sets, batches, k), every primary interval above zero")
