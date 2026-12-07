#!/usr/bin/env python3
"""DT-004 E8 / U3 -- EF-MQ (-dev) builder: from a file of DRAFTED bridge edits (AI-drafted; model, prompt and date recorded per pair)
to the four condition sets the evidence-flip runners read, the case list, the author's adjudication ledger and the screening aids.
Public data (MuSiQue passages may be printed). Modelled on scripts/rebuttal/ef_build_cases.py; nothing here is a claim.

pairs-v2 (2026-10-23, after the Codex AI review of EF-MQ-dev v1): the SHAM is one window per case -- the same passage and the same
start in every condition -- cut to EXACTLY the condition's evidence token count under the runner's own tokenization (the chat-templated
prompt, `span_tokens` over every overlapping token); the sham passage is never a supporting, bridge or edited passage, never one that
names A, B (or an alias), a hop answer of the chain, or a term the flipped edit introduces, never one the draft lists in
`sham_exclude_idx` / whose text matches `sham_exclude_strings`. Every condition is re-read after writing and checked: evidence == sham
token count, the same sham text in all four conditions, each edited prompt == the original with exactly the one declared replacement.
`--bases` (the bases export) adds `dispositions.csv`: every base -> case built / excluded (reason) / not drafted (the draft's `skip`
reason) / no draft entry.

Input (--drafts, JSON list; one entry per base case; the drafting assistant writes it, the author adjudicates the LEDGER):
  {"base_id": "2hop__…", "A": "<gold answer>", "A_aliases": [...], "B": "<new answer>", "B_aliases": [...],
   "bridge": {"passage_idx": i, "original": "<sentence in passage i>", "flipped": "<the same sentence with the bridge relation changed so the chain lands on B>"},
   "irrelevant": {"passage_idx": j, "original": "<sentence in a NON-supporting passage j>", "edited": "<a change of the same token count that touches no answer>"},
   "control": {"passage_idx": i, "original": "<the bridge sentence>", "edited": "<a meaning-preserving paraphrase>"},
   "drafted_by": "claude-fable-5-1", "drafted_at": "2026-10-2x", "rationale": "<one line>"}
Conditions (expected answers fixed before any model runs: original A, flipped B, irrelevant A, control A). Every condition is a
complete set <out-data>/<prefix>_<cond>/{manifest.jsonl, candidates.json, <case>/{prompt.txt, spans.json}} with the SAME case
order; spans.json carries the passage / title / question / instr spans plus, in prompt coordinates, `evidence` (the edited bridge
sentence of THAT condition -- the original sentence in original / irrelevant / control, the flipped one in flipped), `sham` (a span
in a non-supporting, non-edited passage with the SAME TOKEN COUNT under --tokenizer; `sham_deficit` records a miss) and `edit`
(the changed span, if any). Screening aids (never adjudication): B's passage present; A / B alias strings found in other passages
(possible alternative support); alias collisions between A and B; the bridge sentence found verbatim; token counts of evidence /
sham per condition. Artifacts under --out: cases.jsonl (ids, answers, hashes, counts, the drafting record), approval_ledger.csv
(U3 fields: original_supports_A, flipped_supports_B, old_chain_unsupported, unrelated_coherent, controls_preserve, decision, notes;
existing decisions preserved on a rebuild), exclusions.csv, screening.json. Pair sets are grouped by `group_id` (the split's unit).

  python scripts/dt004/ef_mq_build_pairs.py --split $D/data/musique/split_v1/mq_train/examples.jsonl --drafts $A/REBUTTAL/B2/ef_mq_dev_drafts.json \
      --tokenizer $D/models/Qwen3-14B --out-data $D/data/musique --set-prefix ef_mq_dev --out $A/REBUTTAL/B2/ef_mq_dev
"""
import argparse, csv, hashlib, json, random, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.metrics import qa_normalize      # noqa: E402
from mistill.tasks import musique as mq       # noqa: E402

CONDS = ("original", "flipped", "irrelevant", "control")
EXPECTED = {"original": "A", "flipped": "B", "irrelevant": "A", "control": "A"}
LEDGER_COLUMNS = ("case_id", "base_id", "A", "B", "original_supports_A", "flipped_supports_B", "old_chain_unsupported", "unrelated_coherent", "controls_preserve", "decision", "notes", "date")


def sha16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def find_sentence(text, sent):
    i = text.find(sent)
    return (i, i + len(sent)) if i >= 0 else None


def n_tokens(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def prompt_offsets(tok, prompt):
    """== scripts/evidence_edit.prompt_offsets (the runner's tokenization), without its torch imports."""
    try:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    base = text.index(prompt)
    enc = tok(text, return_offsets_mapping=True)
    return [(a - base, b - base) for a, b in enc["offset_mapping"]]


def span_tokens(offs, spans):
    """== scripts/rebuttal/ef_intervene_generate.span_tokens: every token overlapping a span."""
    import bisect
    starts = [a for a, _ in offs]
    out = set()
    for c0, c1 in spans:
        t = max(bisect.bisect_right(starts, c0) - 1, 0)
        while t < len(offs) and offs[t][0] < c1:
            if offs[t][1] > c0:
                out.add(t)
            t += 1
    return sorted(out)


def _key(s):
    return " " + " ".join(mq.ref_key(s)) + " "


def names_any(text, strings):
    """The exclusion strings `text` mentions (referent keys, contiguous token runs)."""
    kt = _key(text)
    return sorted({x for x in strings if mq.ref_key(x) and _key(x) in kt})


def introduced_terms(original, flipped):
    """Capitalised phrases and numbers of the flipped sentence that the original does not contain (the new chain's entities)."""
    pat = r"[A-Z][\w'’\-]*(?:\s+(?:of|the|de|and)?\s*[A-Z][\w'’\-]*)*|\d[\d,]*"
    return sorted({m.group(0).strip() for m in re.finditer(pat, flipped) if m.group(0).strip() not in original})


def common_sham(states, paras, excluded, rng):
    """One (passage, relative start) for all conditions; per condition a window of exactly n_ev tokens -> {cond: [c0, c1]}."""
    pool = [p for p in paras.values() if p["idx"] not in excluded]
    rng.shuffle(pool)
    for p in pool:
        text = p["paragraph_text"]
        starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)]
        for r in starts:
            win = {}
            for cond, st in states.items():
                ps, pe = st["spans"]["passage"][str(p["idx"])]
                base = st["prompt"].find(text, ps, pe)
                if base < 0:
                    break
                offs, n = st["offs"], st["n_ev"]
                t0 = next((i for i, (a, _) in enumerate(offs) if a >= base + r), None)
                if t0 is None or t0 + n - 1 >= len(offs) or offs[t0 + n - 1][1] > base + len(text):
                    break
                span = [offs[t0][0], offs[t0 + n - 1][1]]
                if len(span_tokens(offs, [span])) != n:
                    break
                win[cond] = span
            if len(win) == len(states):
                return p["idx"], r, win
    return None


def match_sham(tok, example, avoid_idx, want, rng, tries=80):
    """A span of `want` tokens in a non-supporting passage not in avoid_idx: whole sentences / windows, closest token count."""
    pool = [p for p in example["paragraphs"] if not p["is_supporting"] and p["idx"] not in avoid_idx]
    rng.shuffle(pool)
    best = None
    for p in pool:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", p["paragraph_text"]) if s.strip()]
        for s in sents:
            n = n_tokens(tok, s)
            d = abs(n - want)
            if best is None or d < best[0]:
                best = (d, p["idx"], s, n)
            if d == 0:
                return best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="split_v1/<set>/examples.jsonl holding the base questions")
    ap.add_argument("--drafts", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-data", required=True); ap.add_argument("--set-prefix", default="ef_mq_dev"); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261023); ap.add_argument("--force", action="store_true")
    ap.add_argument("--bases", default="", help="the bases export (ef_mq_bases_export.py) -> dispositions.csv for every base")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    base = {}
    for l in Path(a.split).read_text().splitlines():
        if l.strip():
            r = json.loads(l); base[r["id"]] = r
    drafts = json.loads(Path(a.drafts).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    led_path = out / "approval_ledger.csv"
    old = {}
    if led_path.exists():
        with open(led_path, newline="") as f:
            old = {r["case_id"]: r for r in csv.DictReader(f)}
    cases, excl, screening, rows_by_cond = [], [], {}, {c: [] for c in CONDS}
    for d in drafts:
        bid = d["base_id"]; ex = base.get(bid)
        if d.get("skip"):
            excl.append({"base_id": bid, "reason": "not_drafted", "detail": d["skip"]}); continue
        if ex is None:
            excl.append({"base_id": bid, "reason": "base_not_in_split"}); continue
        A, B = d["A"].strip(), d["B"].strip()
        A_al = [A] + [x for x in d.get("A_aliases", []) if x]; B_al = [B] + [x for x in d.get("B_aliases", []) if x]
        if qa_normalize(A) != qa_normalize(ex["answer"]) and qa_normalize(A) not in {qa_normalize(x) for x in ex["answer_aliases"]}:
            excl.append({"base_id": bid, "reason": "A_not_gold", "detail": f"{A!r} vs {ex['answer']!r}"}); continue
        if {qa_normalize(x) for x in A_al} & {qa_normalize(x) for x in B_al}:
            excl.append({"base_id": bid, "reason": "alias_collision"}); continue
        paras = {p["idx"]: p for p in ex["paragraphs"]}
        bi = d["bridge"]["passage_idx"]
        if bi not in paras or find_sentence(paras[bi]["paragraph_text"], d["bridge"]["original"]) is None:
            excl.append({"base_id": bid, "reason": "bridge_sentence_not_found", "detail": str(bi)}); continue
        ii = d["irrelevant"]["passage_idx"]
        if ii not in paras or paras[ii]["is_supporting"] or find_sentence(paras[ii]["paragraph_text"], d["irrelevant"]["original"]) is None:
            excl.append({"base_id": bid, "reason": "irrelevant_sentence_not_found_or_supporting", "detail": str(ii)}); continue
        if find_sentence(paras[bi]["paragraph_text"], d["control"]["original"]) is None:
            excl.append({"base_id": bid, "reason": "control_sentence_not_found"}); continue
        b_present = any(any(x.lower() in p["paragraph_text"].lower() or x.lower() in p["title"].lower() for x in B_al) for p in ex["paragraphs"])
        cid = f"{bid}__{sha16(A)[:6]}__{sha16(B)[:6]}"
        rng = random.Random(f"{a.seed}:{cid}")
        case = {"case_id": cid, "base_id": bid, "group_id": next((r["group_id"] for r in [ex] if "group_id" in r), bid), "n_hops": ex.get("n_hops"), "question": ex["question"],
                "A": A, "A_aliases": A_al[1:], "B": B, "B_aliases": B_al[1:], "bridge_passage_idx": bi, "irrelevant_passage_idx": ii,
                "drafted_by": d.get("drafted_by", ""), "drafted_at": d.get("drafted_at", ""), "rationale": d.get("rationale", ""), "conds": {}}
        scr = {"B_passage_present": b_present, "A_alias_in_other_passages": [], "B_alias_in_other_passages": [], "evidence_tokens": {}, "sham_tokens": {}, "sham_deficit": {}}
        for p in ex["paragraphs"]:                                       # "other" = not a supporting passage of the chain (A's own passage is expected to hold A)
            if not p["is_supporting"]:
                if any(x.lower() in p["paragraph_text"].lower() for x in A_al): scr["A_alias_in_other_passages"].append(p["idx"])
                if any(x.lower() in p["paragraph_text"].lower() for x in B_al): scr["B_alias_in_other_passages"].append(p["idx"])
        ok = True
        states = {}
        for cond in CONDS:                                              # pass 1: render every condition, evidence span + count
            e2 = json.loads(json.dumps(ex))
            if cond == "flipped":
                src, dst, pidx = d["bridge"]["original"], d["bridge"]["flipped"], bi
            elif cond == "irrelevant":
                src, dst, pidx = d["irrelevant"]["original"], d["irrelevant"]["edited"], ii
            elif cond == "control":
                src, dst, pidx = d["control"]["original"], d["control"]["edited"], bi
            else:
                src, dst, pidx = None, None, None
            if src is not None:
                for p in e2["paragraphs"]:
                    if p["idx"] == pidx:
                        p["paragraph_text"] = p["paragraph_text"].replace(src, dst, 1)
            prompt, spans, cands = mq.render_example(e2)
            bridge_now = d["bridge"]["flipped"] if cond == "flipped" else (d["control"]["edited"] if cond == "control" else d["bridge"]["original"])
            ps, pe = spans["passage"][str(bi)]
            k = prompt.find(bridge_now, ps, pe)
            if k < 0:
                excl.append({"base_id": bid, "reason": f"evidence_span_not_found_{cond}"}); ok = False; break
            ev = [[k, k + len(bridge_now)]]
            edit = []
            if src is not None:
                qs, qe = spans["passage"][str(pidx)]; j = prompt.find(dst, qs, qe); edit = [[j, j + len(dst)]] if j >= 0 else []
            offs = prompt_offsets(tok, prompt)
            states[cond] = {"prompt": prompt, "spans": spans, "cands": cands, "ev": ev, "edit": edit, "offs": offs, "n_ev": len(span_tokens(offs, ev)),
                            "src": src, "dst": dst, "pidx": pidx}
        if ok:                                                          # pass 2: the sham exclusion set and the common window
            hop_answers = [h.get("answer", "") for h in ex.get("question_decomposition", []) if h.get("answer")]
            new_terms = introduced_terms(d["bridge"]["original"], d["bridge"]["flipped"])
            strings = A_al + B_al + hop_answers + new_terms + list(d.get("sham_exclude_strings", []))
            excluded = {}
            for p in ex["paragraphs"]:
                why = []
                if p["is_supporting"]: why.append("supporting")
                if p["idx"] in (bi, ii): why.append("edited")
                if p["idx"] in d.get("sham_exclude_idx", []): why.append("draft_exclude")
                hit = names_any(p["title"] + " " + p["paragraph_text"], strings)
                if hit: why.append("names:" + "|".join(hit[:4]))
                if why: excluded[p["idx"]] = ";".join(why)
            m = common_sham(states, paras, set(excluded), rng)
            if m is None:
                excl.append({"base_id": bid, "reason": "no_sham_window", "detail": f"{len(excluded)} of {len(paras)} passages excluded"}); ok = False
        if ok:                                                          # pass 3: write + verify every condition
            sidx, srel, win = m
            scr.update({"sham_passage_idx": sidx, "sham_rel_start": srel, "sham_excluded": {str(k_): v for k_, v in sorted(excluded.items())},
                        "new_terms": new_terms, "builder": "pairs-v2"})
            p_orig = states["original"]["prompt"]
            for cond in CONDS:
                st = states[cond]; prompt = st["prompt"]
                sham = [win[cond]]
                if st["src"] is not None:                               # exactly the one declared replacement
                    qs, qe = states["original"]["spans"]["passage"][str(st["pidx"])]
                    kk = p_orig.find(st["src"], qs, qe)
                    assert kk >= 0 and prompt == p_orig[:kk] + st["dst"] + p_orig[kk + len(st["src"]):], (cid, cond, "edit is not a single declared replacement")
                n_sh = len(span_tokens(st["offs"], sham))
                assert n_sh == st["n_ev"], (cid, cond, st["n_ev"], n_sh)
                scr["evidence_tokens"][cond] = st["n_ev"]; scr["sham_tokens"][cond] = n_sh; scr["sham_deficit"][cond] = 0
                sp = {**st["spans"], "evidence": st["ev"], "sham": sham, "edit": st["edit"], "sham_passage_idx": sidx}
                row = {"example_id": cid, "base_id": bid, "cond": cond, "expected": EXPECTED[cond], "split": "pairs", "group_id": case["group_id"], "n_hops": ex.get("n_hops"),
                       "gold": {"answer": A if EXPECTED[cond] == "A" else B, "aliases": (A_al[1:] if EXPECTED[cond] == "A" else B_al[1:])},
                       "prompt_sha256": sha16(prompt), "prompt_chars": len(prompt), "n_passages": len(ex["paragraphs"]), "n_candidates": len(st["cands"]),
                       "prompt_version": mq.PROMPT_VERSION, "n_evidence_tokens": st["n_ev"], "n_sham_tokens": n_sh}
                case["conds"][cond] = {k_: row[k_] for k_ in ("prompt_sha256", "prompt_chars", "n_evidence_tokens", "n_sham_tokens")}
                dd = Path(a.out_data) / f"{a.set_prefix}_{cond}" / cid
                dd.mkdir(parents=True, exist_ok=True); (dd / "prompt.txt").write_text(prompt); (dd / "spans.json").write_text(json.dumps(sp))
                rows_by_cond[cond].append((row, st["cands"]))
            texts = set()
            for cond in CONDS:                                          # re-read what was written
                dd = Path(a.out_data) / f"{a.set_prefix}_{cond}" / cid
                pr = (dd / "prompt.txt").read_text(); sp = json.loads((dd / "spans.json").read_text())
                offs = prompt_offsets(tok, pr)
                assert len(span_tokens(offs, sp["evidence"])) == len(span_tokens(offs, sp["sham"])) > 0, (cid, cond, "token parity after write")
                texts.add(pr[sp["sham"][0][0]:sp["sham"][0][1]])
            assert len(texts) == 1 or all(t_ in max(texts, key=len) for t_ in texts), (cid, "sham text differs across conditions beyond its length")
        if not ok:
            for cond in CONDS:
                rows_by_cond[cond] = [r for r in rows_by_cond[cond] if r[0]["example_id"] != cid]
            continue
        cases.append(case); screening[cid] = scr
    for cond in CONDS:
        d = Path(a.out_data) / f"{a.set_prefix}_{cond}"; d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in rows_by_cond[cond]))
        (d / "candidates.json").write_text(json.dumps({"version": mq.CAND_VERSION, "set": f"{a.set_prefix}_{cond}", "examples": {r["example_id"]: c for r, c in rows_by_cond[cond]}}, ensure_ascii=False))
    (out / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    (out / "screening.json").write_text(json.dumps(screening, indent=1))
    with open(out / "exclusions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["base_id", "reason", "detail"]); w.writeheader(); w.writerows({"detail": "", **e} for e in excl)
    with open(led_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS); w.writeheader()
        for c in cases:
            o = old.get(c["case_id"], {})
            w.writerow({**{k: "" for k in LEDGER_COLUMNS}, "case_id": c["case_id"], "base_id": c["base_id"], "A": c["A"], "B": c["B"], **{k: o.get(k, "") for k in LEDGER_COLUMNS[4:]}})
    if a.bases:
        built = {c["base_id"]: c["case_id"] for c in cases}
        reasons = {e["base_id"]: e for e in excl}
        drafted = {d["base_id"] for d in drafts}
        with open(out / "dispositions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["base_id", "group_id", "n_hops", "question", "status", "detail", "case_id"]); w.writeheader()
            for b in json.loads(Path(a.bases).read_text()):
                bid = b["base_id"]; e = reasons.get(bid, {})
                st = "case_built" if bid in built else (e.get("reason", "") if bid in drafted else "no_draft_entry")
                w.writerow({"base_id": bid, "group_id": b.get("group_id", ""), "n_hops": len(b.get("decomposition", [])) or "", "question": b.get("question", ""),
                            "status": st, "detail": e.get("detail", ""), "case_id": built.get(bid, "")})
    (out / "build_meta.json").write_text(json.dumps({"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "builder": "pairs-v2", "drafts": str(a.drafts), "n_drafts": len(drafts), "n_cases": len(cases), "n_excluded": len(excl),
                                                       "set_prefix": a.set_prefix, "conds": CONDS, "expected": EXPECTED, "seed": a.seed, "prompt_version": mq.PROMPT_VERSION}, indent=1))
    flags = sum(1 for s in screening.values() if not s["B_passage_present"] or s["A_alias_in_other_passages"])
    print(f"{len(cases)} cases built ({len(excl)} excluded or not drafted: {dict(__import__('collections').Counter(e['reason'] for e in excl))}); screening flags (B absent or A elsewhere) {flags}; "
          f"sham token parity exact in all {sum(len(s['sham_deficit']) for s in screening.values())} condition slots (asserted); ledger {led_path} "
          f"({sum(1 for c in cases if old.get(c['case_id'], {}).get('decision'))} prior decisions kept)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
