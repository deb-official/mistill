"""Label-set selection tasks for the DT-005 screen: EURLEX57K EuroVoc coding (`eurlex`) and LF-WikiSeeAlso-320K "See also"
selection (`wikiseealso`) as registry tasks sharing one adapter (the record: stamp `review simulation/next_task_screen_record_
2026-10-27.md`; PROVISIONAL, development only).

Prompt: a per-example candidate list (gold-free retrieval, top-K, shown in alphabetical order), the document, an instruction
fixing a final section of one candidate per line ("Final concepts:" / "Final titles:"). Candidates are the example's own list
(`candidates.json`, written at render time), so the token trie is per example, as for MuSiQue.

Events, at the FINAL list only (site "final", the primary site as in DT-004 v1.1):
  P2    at every token of an emitted candidate X where another candidate of the example continues the same prefix
        (competitors = those continuations), and at X's end-of-item token against the candidates that extend X;
  P2C   at an emitted X against a candidate Y that the REASONING named and the final list does NOT contain, when the pair
        passes the task's competition rule -- EURLEX: Y broader / narrower / a sibling (shared broader term) of X in the
        frozen EuroVoc snapshot (the ICD sibling rule's analogue plus the rejection the co-applicable EuroVoc space needs);
        Wikipedia (no taxonomy): X and Y named together in one reasoning sentence. The event sits at the first token where
        the two sequences differ, or at the end-of-item token when one is a prefix of the other.
  NULL  reasoning positions far from any candidate mention (calibration), as in the other tasks.
"Named" in the reasoning = a longest-match, non-overlapping occurrence of the candidate (case-insensitive) that is quoted / bold /
backticked or opens a list line; a bare occurrence ("milk" in "the price of milk", "the European Union" as an actor) is not a
naming (counted as a diagnostic only). Parser: the last final-section header after </think> and its bullet lines. Scorer: set P / R / F1 against the
gold candidates (case-folded), micro-F1 aggregate. Public data: text may be printed."""
from __future__ import annotations

import bisect
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .. import mech as M
from ..buckets import Bucket, _SENT, _sentences
from ..events import Event, N_NULL, NULL_GAP, encode_with_offsets
from .base import TaskSpec
from .musique import CandidateTrie

ADAPTER_VERSION = "ls-v1"
MAX_ITEMS = 60
DOC_WINDOW = 32
_ITEM_RE = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)])[ \t]+(.+?)[ \t]*$")
_QUOTES_OPEN = "\"'“‘`*"
# ls-v2 (2026-10-27, the one documented revision of the EURLEX screen, after the v1 audit): the sentence that names both X and Y
# must carry one of these contrast markers -- contrastive connectives, a disjunction, a comparative, the latter / former, a
# negation. Frozen with ls-v2; audited on fresh inputs.
_CUE_RE = re.compile(r"\b(?:but|however|rather|instead|whereas|although|though|yet|or|than|latter|former|better|"
                     r"more (?:specific|precise|accurate|appropriate|relevant|general|direct|directly)|not|no)\b|n't\b", re.I)
_QUOTES_CLOSE = "\"'”’`*"


@dataclass(frozen=True)
class LabelSetConfig:
    name: str
    cand_header: str
    doc_header: str
    final_header: str
    instructions: dict              # version -> text
    prompt_version: str
    p2c_rule: str                   # "taxonomy" | "comention"
    item_noun: str
    adapter: str = "ls-v1"
    p2c_comention: bool = False     # ls-v2: the taxonomy rule also requires X and Y named in ONE reasoning sentence ...
    p2c_cue: bool = False           # ... that carries a contrast marker (_CUE_RE)
    list_copy_min: int = 0          # ls-v2: a run of >= this many bare candidate lines reproduces the list -- not namings (0 = off)
    trace_site: bool = False        # eurlex_t: also events at each candidate's FIRST naming in the reasoning (site "trace")
    trace_only: bool = False        # eurlex_to: keep only the trace-site events and the NULL baseline (the trace-site assay's cost)
    quote_punct: bool = False       # eurlex_to_r1: punctuation inside the closing quote ("cereals.", 'fishery management,') still quotes


def _fold(s):
    return " ".join((s or "").casefold().split())


def _closes_after_punct(text, e):
    """r1: a run of sentence punctuation right after the candidate, then a closing quote ("cereals." / 'fishery management,')."""
    j = e
    while j < len(text) and text[j] in ".,;:!?":
        j += 1
    return j > e and j < len(text) and text[j] in _QUOTES_CLOSE


def _clean_item(s):
    s = s.strip()
    for a, b in (("**", "**"), ("`", "`"), ('"', '"'), ("“", "”"), ("'", "'")):
        if len(s) > len(a) + len(b) and s.startswith(a) and s.endswith(b):
            s = s[len(a):-len(b)].strip()
    return s.rstrip(".,;").strip()


class CandidateStore:
    """`<data>/candidates.json` -> per-example candidate dicts {surface, id, rank, score, broader, mt}."""

    def __init__(self, path, tok=None, mode="char"):
        d = json.loads(Path(path).read_text())
        self.version = d.get("version", "?"); self.examples = d["examples"]; self.tok = tok

    def for_example(self, example_id):
        return [dict(c, role="list") for c in self.examples[example_id]]


class LabelSetTask:
    def __init__(self, cfg: LabelSetConfig):
        self.cfg = cfg
        self.spec = TaskSpec(name=cfg.name, event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                             phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="micro_f1",
                             validity_key="answer_valid_rate", locus_suffix=None, gold_kind="labels")
        self.instruction = cfg.instructions[cfg.prompt_version]

    # ------------------------------------------------------------------ prompt, spans, buckets
    def build_prompt(self, example):
        """example = {"candidates": [surface, ...] (any order; shown alphabetically), "document": str, optional "prompt_version"}
        -> (prompt, spans). The instruction is the registered version (default: the config's); a stored prompt names its own
        version (prompt_version_of), so every version stays readable."""
        instruction = self.cfg.instructions[example.get("prompt_version") or self.cfg.prompt_version]
        cands = sorted(example["candidates"], key=lambda s: (s.casefold(), s))
        parts, pos, spans = [self.cfg.cand_header], len(self.cfg.cand_header), {"cand": {}}
        for c in cands:
            line = f"- {c}\n"
            spans["cand"][c] = [pos + 2, pos + 2 + len(c)]
            parts.append(line); pos += len(line)
        doc = "\n" + self.cfg.doc_header
        parts.append(doc); pos += len(doc)
        spans["doc"] = [pos, pos + len(example["document"])]
        parts.append(example["document"] + "\n\n"); pos += len(example["document"]) + 2
        spans["instr"] = [pos, pos + len(instruction)]
        parts.append(instruction + "\n")
        return "".join(parts), spans

    def prompt_version_of(self, prompt):
        for v, ins in self.cfg.instructions.items():
            if prompt.rstrip().endswith(ins):
                return v
        raise ValueError("prompt ends with no registered instruction version")

    def spans_from_prompt(self, prompt):
        assert prompt.startswith(self.cfg.cand_header), "prompt does not start with the candidate header"
        ins = self.cfg.instructions[self.prompt_version_of(prompt)]
        i0 = prompt.rindex(ins)
        d0 = prompt.index("\n" + self.cfg.doc_header) + 1 + len(self.cfg.doc_header)
        spans = {"cand": {}, "doc": [d0, i0 - 2], "instr": [i0, i0 + len(ins)]}
        pos = len(self.cfg.cand_header)
        for line in prompt[pos:d0 - len(self.cfg.doc_header) - 1].splitlines(keepends=True):
            if line.startswith("- "):
                c = line[2:].rstrip("\n")
                spans["cand"][c] = [pos + 2, pos + 2 + len(c)]
            pos += len(line)
        return spans

    def build_buckets(self, prompt, trace, prompt_offset=0):
        sp = self.spans_from_prompt(prompt)
        b = [Bucket("other", "other", -1, -1), Bucket("header", "header", 0, len(self.cfg.cand_header))]
        for c, (s, e) in sorted(sp["cand"].items(), key=lambda kv: kv[1][0]):
            b.append(Bucket(f"line:{c}", "line", s, e, c))
        s, e = sp["doc"]
        words = list(re.finditer(r"\S+", prompt[s:e]))
        for n, w0 in enumerate(range(0, len(words), DOC_WINDOW)):
            ws = words[w0:w0 + DOC_WINDOW]
            b.append(Bucket(f"note:{n}", "note", s + ws[0].start(), s + ws[-1].end()))
        i0, i1 = sp["instr"]; b.append(Bucket("instr", "instr", i0, i1))
        b += _sentences(trace, len(prompt), "trace")
        if prompt_offset:
            for x in b[1:]:
                x.start += prompt_offset; x.end += prompt_offset
        return b

    # ------------------------------------------------------------------ inventory
    def valid_set(self, data_dir):
        return None

    def load_inventory(self, data_dir, tok, mode="char", inventory_path=None):
        return CandidateStore(Path(inventory_path) if inventory_path else Path(data_dir) / "candidates.json", tok, mode)

    def example_context(self, inv, example_id):
        return inv.for_example(example_id)

    # ------------------------------------------------------------------ parsing and scoring
    def final_items(self, trace):
        """[(start, end, cleaned surface)] of the final section's bullet items in trace coordinates, and whether the
        section was found. Only text after a closed </think> counts; an unclosed reasoning block has no final list."""
        if "</think>" in trace:
            base = trace.rindex("</think>") + len("</think>")
        elif "<think>" in trace:
            return [], False
        else:
            base = 0
        tail = trace[base:]
        hdr = list(re.finditer(r"^[ \t]*(?:\*\*|#+[ \t]*)?" + re.escape(self.cfg.final_header.rstrip(":")) + r"[ \t]*:?(?:\*\*)?[ \t]*(.*)$", tail, re.M | re.I))
        if not hdr:
            return [], False
        h = hdr[-1]
        out, pos = [], h.end() + 1
        if h.group(1).strip().casefold() in ("none", "none.", "(none)"):
            return [], True
        for line in tail[pos:].splitlines(keepends=True):
            m = _ITEM_RE.match(line.rstrip("\n"))
            if m:
                raw = m.group(1); s0 = pos + m.start(1)
                core = _clean_item(raw)
                if core:
                    a = s0 + raw.index(core) if core in raw else s0
                    out.append((base + a, base + a + len(core), core))
            elif line.strip() and out:
                break
            pos += len(line)
        return out[:MAX_ITEMS], True

    def parse_answer(self, text, valid=None, thinking=True, truncated=False):
        if truncated:
            return [], False
        items, found = self.final_items(text)
        return [s for _, _, s in items], bool(found)

    def degenerate(self, pred, n_gen, cap):
        return bool((n_gen is not None and cap and int(n_gen) >= int(cap)) or len(pred) >= MAX_ITEMS)

    @staticmethod
    def gold_list(gold):
        return list(gold.get("titles", [])) if isinstance(gold, dict) else list(gold)

    def score_example(self, pred, gold):
        p = {_fold(x) for x in (pred or [])}; g = {_fold(x) for x in self.gold_list(gold)}
        tp = len(p & g)
        prec = tp / len(p) if p else 0.0; rec = tp / len(g) if g else 0.0
        return {"tp": tp, "n_pred": len(p), "n_gold": len(g), "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}

    def aggregate(self, rows):
        n = len(rows)
        sc = [self.score_example(r["pred"] if r.get("answer_valid") else [], r["gold"]) for r in rows]
        tp = sum(s["tp"] for s in sc); npred = sum(s["n_pred"] for s in sc); ngold = sum(s["n_gold"] for s in sc)
        mp = tp / npred if npred else 0.0; mr = tp / ngold if ngold else 0.0
        return {"n": n, "micro_precision": mp, "micro_recall": mr, "micro_f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
                "sample_f1": sum(s["f1"] for s in sc) / n, "answer_valid_rate": sum(bool(r.get("answer_valid")) for r in rows) / n,
                "hit_cap_rate": sum(bool(r.get("hit_cap")) for r in rows) / n, "mean_pred": npred / n,
                "mean_gen_tokens": sum(r.get("n_gen_tokens", 0) for r in rows) / n,
                "per_instance": {"f1": [s["f1"] for s in sc], "tp": [s["tp"] for s in sc], "n_pred": [s["n_pred"] for s in sc], "n_gold": [s["n_gold"] for s in sc]}}

    # ------------------------------------------------------------------ events
    def namings(self, reasoning, cands):
        """Longest-match, non-overlapping candidate occurrences in the reasoning (case-insensitive) and whether each is a
        NAMING: [(start, end, ci, form)], form in quoted (quotes / bold / backticks around it) / list (it opens a list line)
        / bare. Only quoted and list occurrences name a candidate (ls-v1); bare ones are returned for the diagnostics."""
        occ = []
        for ci, c in enumerate(cands):
            if not c["surface"].strip():
                continue
            for m in re.finditer(r"(?<!\w)" + re.escape(c["surface"]) + r"(?!\w)", reasoning, re.I):
                occ.append((m.start(), m.end(), ci))
        occ.sort(key=lambda o: (o[0], -(o[1] - o[0])))
        copied = self._list_copy_spans(reasoning, cands) if self.cfg.list_copy_min else []
        out, last = [], -1
        for s, e, ci in occ:
            if s < last:
                continue
            last = e
            if any(a <= s < b for a, b in copied):
                continue                                              # ls-v2: a reproduction of the list names nothing
            before = reasoning[s - 1] if s > 0 else "\n"
            after = reasoning[e] if e < len(reasoning) else "\n"
            line0 = reasoning.rfind("\n", 0, s) + 1
            if before in _QUOTES_OPEN and after in _QUOTES_CLOSE:
                form = "quoted"
            elif self.cfg.quote_punct and before in _QUOTES_OPEN and _closes_after_punct(reasoning, e):
                form = "quoted"
            elif re.fullmatch(r"[ \t]*(?:[-*•]|\d+[.)])[ \t]+(?:\*\*|\"|'|`)?", reasoning[line0:s]):
                form = "list"
            else:
                form = "bare"
            out.append((s, e, ci, form))
        return out

    def _list_copy_spans(self, reasoning, cands):
        """[(start, end)] of runs of >= list_copy_min consecutive lines that are a bare candidate surface after a bullet (no
        commentary) -- a scan / reproduction of the candidate block, the clinical audit's "enumeration"."""
        surf = {_fold(c["surface"]) for c in cands}
        spans, run0, n, pos = [], None, 0, 0
        for line in reasoning.splitlines(keepends=True):
            m = _ITEM_RE.match(line.rstrip("\n"))
            bare = bool(m) and _fold(_clean_item(m.group(1))) in surf
            if bare:
                run0 = pos if run0 is None else run0; n += 1
            else:
                if run0 is not None and n >= self.cfg.list_copy_min:
                    spans.append((run0, pos))
                run0, n = None, 0
            pos += len(line)
        if run0 is not None and n >= self.cfg.list_copy_min:
            spans.append((run0, pos))
        return spans

    def relation(self, a, b):
        """Taxonomy relation of candidate dicts a (emitted) and b (alternative) from their stored snapshot fields."""
        ba, bb = set(a.get("broader") or []), set(b.get("broader") or [])
        if b.get("id") and b["id"] in ba:
            return "broader"
        if a.get("id") and a["id"] in bb:
            return "narrower"
        if ba & bb:
            return "sibling"
        ma = set(a["mt"] if isinstance(a.get("mt"), list) else [a.get("mt")] if a.get("mt") else [])
        mb = set(b["mt"] if isinstance(b.get("mt"), list) else [b.get("mt")] if b.get("mt") else [])
        if ma & mb:
            return "same_mt"
        return "none"

    def extract_events(self, trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL):
        cands = [dict(c) for c in (ctx or [])]
        by_exact = {c["surface"]: i for i, c in enumerate(cands)}
        by_fold = {}
        for i, c in enumerate(cands):
            by_fold.setdefault(_fold(c["surface"]), i)
        cut = trace.rindex("</think>") if "</think>" in trace else len(trace)
        reasoning = trace[:cut]
        items, found = self.final_items(trace)
        final_ci, case_mismatch, unmatched, matched = set(), 0, 0, []
        for s, e, surf in items:
            if surf in by_exact:
                matched.append((s, e, by_exact[surf])); final_ci.add(by_exact[surf])
            elif _fold(surf) in by_fold:
                case_mismatch += 1; final_ci.add(by_fold[_fold(surf)])
            else:
                unmatched += 1
        gold_f = {_fold(x) for x in self.gold_list(gold)} if gold else set()
        trie = CandidateTrie(cands, tok)
        ids, offsets = encode_with_offsets(tok, trace)
        nm = self.namings(reasoning, cands)
        named_pos = defaultdict(list)                                 # ci -> token index lists of its namings
        sent_of = {}
        sents = [0] + [m.end() for m in _SENT.finditer(reasoning)]  # sentence start offsets (the bucket splitter)
        forms = defaultdict(int)
        bare_ci = set()
        for s, e, ci, form in nm:
            forms[form] += 1
            if form == "bare":
                bare_ci.add(ci); continue
            named_pos[ci].append([i for i, (a, b) in enumerate(offsets) if a < e and b > s])
            sent_of.setdefault(ci, set()).add(bisect.bisect_right(sents, s) - 1)
        cue_sents = set()
        if self.cfg.p2c_cue:
            ends = sents[1:] + [len(reasoning)]
            cue_sents = {i for i, (a, b) in enumerate(zip(sents, ends)) if _CUE_RE.search(reasoning[a:b])}
        events, cand_tokens = [], set()
        for lst in named_pos.values():
            for t in lst:
                cand_tokens.update(t)
        n_bad = n_rule_fail = n_pairs = 0
        p2c_pairs = []
        for mi, (start, end, ci) in enumerate(matched):
            toks = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
            spaced = bool(toks) and offsets[toks[0]][0] < start
            surf = cands[ci]["surface"]
            ref = trie.ids.get((surf, spaced))
            ok = bool(toks) and ref is not None and [ids[i] for i in toks] == ref and offsets[toks[-1]][1] == end and len(toks) == len(ref)
            cand_tokens.update(toks)
            if not ok or toks[0] == 0:
                n_bad += 1; continue
            offs = trie.offs.get((surf, spaced), [])
            is_gold = _fold(surf) in gold_f
            nxt = toks[-1] + 1 if toks[-1] + 1 < len(ids) else None   # the end-of-item token in context
            for k in range(len(ref)):                                    # P2 within X
                comp = trie.competitors(spaced, ref, k, ci)
                if comp:
                    events.append(Event("P2", toks[k] - 1, ref[k], comp, surf, mi, offs[k], surf[:offs[k]], is_gold, False, tokenization_ok=ok, site="final"))
            if nxt is not None:                                           # P2 at the end of X: stop vs the candidates extending X
                ext = trie.next.get((spaced, tuple(ref)), {})
                comp = sorted(t for t, owners in ext.items() if t != ids[nxt] and (owners - {ci}))
                if comp:
                    events.append(Event("P2", toks[-1], ids[nxt], comp, surf, mi, len(surf), surf, is_gold, False, tokenization_ok=ok, site="final"))
            S = [t for lst in named_pos.get(ci, []) for t in lst]
            for cj in sorted(named_pos):                                  # P2C against named, rejected alternatives
                if cj == ci or cj in final_ci:
                    continue
                n_pairs += 1
                rel = self.relation(cands[ci], cands[cj])
                shared = sent_of.get(ci, set()) & sent_of.get(cj, set())
                together = bool(shared)
                cued = bool(shared & cue_sents)
                passes = rel in ("broader", "narrower", "sibling") if self.cfg.p2c_rule == "taxonomy" else together
                if passes and self.cfg.p2c_comention:
                    passes = together and (cued or not self.cfg.p2c_cue)
                if not passes:
                    n_rule_fail += 1; continue
                ref_j = trie.seq(cj, spaced)
                if not ref_j:
                    continue
                kd = next((k for k in range(min(len(ref), len(ref_j))) if ref[k] != ref_j[k]), None)
                if kd is not None:
                    q, tgt, comp_id, ch = toks[kd] - 1, ref[kd], ref_j[kd], offs[kd]
                elif len(ref) < len(ref_j) and nxt is not None:           # X is a prefix of Y: the decision is to stop
                    q, tgt, comp_id, ch = toks[-1], ids[nxt], ref_j[len(ref)], len(surf)
                elif len(ref) > len(ref_j) and nxt is not None:           # Y is a prefix of X: the decision is to continue
                    q, tgt, comp_id, ch = toks[len(ref_j)] - 1, ref[len(ref_j)], ids[nxt], offs[len(ref_j)]
                else:
                    continue
                if tgt == comp_id:
                    continue
                N = [t for lst in named_pos[cj] for t in lst]
                events.append(Event("P2C", q, tgt, [comp_id], surf, mi, ch, surf[:ch], is_gold, True, sibling=cands[cj]["surface"],
                                    repeat=bool(S), S_positions=S, N_positions=N, tokenization_ok=ok, site="final"))
                p2c_pairs.append({"code": surf, "sibling": cands[cj]["surface"], "rel": rel, "comention": together, "cued": cued, "q": q,
                                  "code_gold": is_gold, "sibling_gold": _fold(cands[cj]["surface"]) in gold_f})
        n_p2_t = n_p2c_t = n_bad_t = 0
        if self.cfg.trace_site:
            # eurlex_t (the screen's additional test, 2026-10-27): the clinical definition's site -- each candidate's FIRST naming
            # (quoted / list form) in the reasoning: P2 at every trie-divergent token of the naming; P2C against every candidate
            # named EARLIER in the reasoning that passes the task's relation rule, at the first differing token (no rejection
            # condition, as clinically). Same tokenization check as the final site; a prefix pair has no in-prose decision (skipped).
            earlier, seen_ci, mi_t = [], set(), 0
            for s0, e0, ci, form in nm:
                if form == "bare" or ci in seen_ci:
                    continue
                seen_ci.add(ci)
                toks = [i for i, (a, b) in enumerate(offsets) if a < e0 and b > s0]
                spaced = bool(toks) and offsets[toks[0]][0] < s0
                surf = cands[ci]["surface"]
                ref = trie.ids.get((surf, spaced))
                ok = bool(toks) and ref is not None and [ids[i] for i in toks] == ref and offsets[toks[-1]][1] == e0 and len(toks) == len(ref)
                if not ok or toks[0] == 0:
                    n_bad_t += 1; earlier.append(ci); continue
                offs = trie.offs.get((surf, spaced), [])
                is_gold = _fold(surf) in gold_f
                for k in range(len(ref)):
                    comp = trie.competitors(spaced, ref, k, ci)
                    if comp:
                        events.append(Event("P2", toks[k] - 1, ref[k], comp, surf, mi_t, offs[k], surf[:offs[k]], is_gold, bool(earlier),
                                            tokenization_ok=True, site="trace")); n_p2_t += 1
                for cj in earlier:
                    rel = self.relation(cands[ci], cands[cj])
                    if self.cfg.p2c_rule == "taxonomy" and rel not in ("broader", "narrower", "sibling"):
                        continue
                    ref_j = trie.seq(cj, spaced)
                    kd = next((k for k in range(min(len(ref), len(ref_j))) if ref[k] != ref_j[k]), None) if ref_j else None
                    if kd is None:
                        continue
                    events.append(Event("P2C", toks[kd] - 1, ref[kd], [ref_j[kd]], surf, mi_t, offs[kd], surf[:offs[kd]], is_gold, True,
                                        sibling=cands[cj]["surface"], repeat=False, tokenization_ok=True, site="trace")); n_p2c_t += 1
                earlier.append(ci); mi_t += 1
        rng = random.Random(seed)
        near = set()
        for t in cand_tokens:
            near.update(range(t - NULL_GAP, t + NULL_GAP + 1))
        r_end = next((i for i, (a, b) in enumerate(offsets) if a >= cut), len(ids))
        cand_pos = [i for i in range(1, min(r_end, len(ids) - 1)) if i not in near]
        rng.shuffle(cand_pos)
        firsts = sorted(trie.first.get(True, set()))
        if len(firsts) >= 2:
            for q in sorted(cand_pos[:n_null]):
                tid = rng.choice(firsts)
                events.append(Event("NULL", q, tid, [t for t in firsts if t != tid]))
        if self.cfg.trace_only:
            events = [e for e in events if e.kind == "NULL" or e.site == "trace"]
        events.sort(key=lambda e: (-e.q, e.kind))
        summary = {"n_tokens": len(ids), "adapter": self.cfg.adapter, "task": self.cfg.name, "p2c_rule": self.cfg.p2c_rule,
                   "p2c_comention": self.cfg.p2c_comention, "p2c_cue": self.cfg.p2c_cue, "list_copy_min": self.cfg.list_copy_min,
                   "final_found": found, "n_items": len(items), "n_matched": len(matched), "n_case_mismatch": case_mismatch,
                   "n_unmatched": unmatched, "n_bad_tokenization": n_bad, "n_candidates": len(cands),
                   "n_named": len(named_pos), "naming_forms": dict(forms), "n_named_rejected": sum(1 for c in named_pos if c not in final_ci),
                   "n_bare_only": len(bare_ci - set(named_pos)),
                   "p2c_pairs_considered": n_pairs, "p2c_rule_fail": n_rule_fail, "p2c_pairs": p2c_pairs,
                   **{k: sum(1 for e in events if e.kind == k) for k in ("P2", "P2C", "NULL")},
                   "P2_final": sum(1 for e in events if e.kind == "P2"), "P2C_final": sum(1 for e in events if e.kind == "P2C"),
                   "final_events": sum(1 for e in events if e.site == "final"),
                   "P2_trace": n_p2_t, "P2C_trace": n_p2c_t, "trace_bad_tokenization": n_bad_t,
                   "surfaces": {c["surface"]: [c["surface"]] for c in cands}}
        return events, summary

    def teacher_events(self, events, offsets, text_offset, buckets, text, ctx=None):
        """MechEvents: self_line = the emitted candidate's line in the list, sibling_lines = the alternative's, S / N, prefix."""
        sp = self.spans_from_prompt(text[:text_offset])["cand"]
        out = []
        for e in events:
            if e.kind not in ("P2", "P2C"):
                continue
            anchor = text_offset + offsets[e.q][1]
            while anchor < len(text) and text[anchor].isspace():
                anchor += 1
            spans = {"self_line": [tuple(sp[e.code])] if e.code in sp else [], "sibling_lines": [tuple(sp[e.sibling])] if e.sibling in sp else [],
                     "S": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.S_positions],
                     "N": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.N_positions]}
            code_start = anchor - e.char_index
            spans["prefix"] = [(code_start, anchor)] if anchor > code_start else []
            spans["region"] = spans["self_line"] + spans["S"] + spans["prefix"]
            out.append(M.MechEvent(e.kind, e.code, e.mention_index, e.char_index, anchor, e.target_id, list(e.competitor_ids),
                                   {k: M._norm_spans(v) for k, v in spans.items()}))
        return out

    # ------------------------------------------------------------------ probe, donors, A / B
    def probe_stats(self, txt, mode="answer"):
        items, found = self.final_items(txt if mode != "answer" else "<think>\n</think>\n" + txt)
        return {"has_answer": found, "n_items": len(items), "think_closed": ("</think>" in txt) if mode != "answer" else True}

    @staticmethod
    def probe_summary(out):
        n = max(len(out), 1)
        return {"probe_n_notes": len(out), "probe_has_answer": round(sum(bool(o["has_answer"]) for o in out) / n, 2),
                "probe_items": round(sum(o["n_items"] for o in out) / n, 1),
                "probe_think_closed": round(sum(bool(o["think_closed"]) for o in out) / n, 2),
                "probe_new_tokens": round(sum(o["n_new"] for o in out) / n, 1)}

    @staticmethod
    def donor_compatible(e, d):
        return d.kind == e.kind and d.target_id != e.target_id

    @staticmethod
    def classify_ab(pred, A, B):
        p = {_fold(x) for x in pred}
        a, b = _fold(A) in p, _fold(B) in p
        return "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"


EURLEX_INSTR = {"v1": ("INSTRUCTIONS\nAssign EuroVoc concepts to the EU legal act above, choosing only from the candidate concepts listed at the top. "
                       "Reason step by step, then end your answer with a final section in exactly this form:\nFinal concepts:\n- <concept>\n- <concept>\n"
                       "Copy each chosen concept exactly as it is written in the candidate list, one per line, and write nothing after the list.")}
EURLEX_INSTR["v2"] = ("INSTRUCTIONS\nAssign EuroVoc concepts to the EU legal act above, choosing only from the candidate concepts listed at the top. "
                      "EuroVoc indexers usually assign about five concepts to an act, for its main subjects; leave out concepts for minor or "
                      "incidental points. Reason step by step, then end your answer with a final section in exactly this form:\nFinal concepts:\n"
                      "- <concept>\n- <concept>\nCopy each chosen concept exactly as it is written in the candidate list, one per line, and write "
                      "nothing after the list.")
WIKI_INSTR = {"v1": ("INSTRUCTIONS\nChoose, from the candidate titles listed at the top, the Wikipedia articles that belong in this article's \"See also\" "
                     "section. Reason step by step, then end your answer with a final section in exactly this form:\nFinal titles:\n- <title>\n- <title>\n"
                     "Copy each chosen title exactly as it is written in the candidate list, one per line, and write nothing after the list.")}

EURLEX = LabelSetTask(LabelSetConfig(name="eurlex", cand_header="CANDIDATE EUROVOC CONCEPTS\n\n", doc_header="DOCUMENT\n\n", final_header="Final concepts:",
                                     instructions=EURLEX_INSTR, prompt_version="v1", p2c_rule="taxonomy", item_noun="concept"))
WIKI = LabelSetTask(LabelSetConfig(name="wikiseealso", cand_header="CANDIDATE ARTICLE TITLES\n\n", doc_header="ARTICLE\n\n", final_header="Final titles:",
                                   instructions=WIKI_INSTR, prompt_version="v1", p2c_rule="comention", item_noun="title"))
WIKI_INSTR["v2"] = ("INSTRUCTIONS\nChoose, from the candidate titles listed at the top, the Wikipedia articles that belong in this article's \"See also\" "
                    "section. A See also section usually lists two to five closely related articles; leave out loosely related topics. Reason "
                    "step by step, then end your answer with a final section in exactly this form:\nFinal titles:\n- <title>\n- <title>\n"
                    "Copy each chosen title exactly as it is written in the candidate list, one per line, and write nothing after the list.")
# ls-v2 = the EURLEX screen's one documented revision (record §7): prompt v2 (the native indexing depth), reproduced candidate lists
# are not namings, P2C pairs a rejected Y only with an X named in the same reasoning sentence carrying a contrast marker. `eurlex`
# keeps ls-v1 unchanged (its Stage-B / Stage-C outputs are read with it).
EURLEX_V2 = LabelSetTask(LabelSetConfig(name="eurlex_v2", cand_header="CANDIDATE EUROVOC CONCEPTS\n\n", doc_header="DOCUMENT\n\n",
                                        final_header="Final concepts:", instructions=EURLEX_INSTR, prompt_version="v2", p2c_rule="taxonomy",
                                        item_noun="concept", adapter="ls-v2", p2c_comention=True, p2c_cue=True, list_copy_min=8))
# The Wikipedia screen's one documented revision (record §7), the same three fixes: prompt v2 (the native depth of a See also
# section), reproduced candidate lists are not namings, the co-mention sentence must carry a contrast marker; the renderer also drops
# case-variant duplicate titles and variants of the article's own title (render_screen.py --task wikiseealso_v2).
WIKI_V2 = LabelSetTask(LabelSetConfig(name="wikiseealso_v2", cand_header="CANDIDATE ARTICLE TITLES\n\n", doc_header="ARTICLE\n\n", final_header="Final titles:",
                                      instructions=WIKI_INSTR, prompt_version="v2", p2c_rule="comention", item_noun="title", adapter="ls-v2",
                                      p2c_comention=True, p2c_cue=True, list_copy_min=8))
# eurlex_t (the screen's additional test, 2026-10-27): `eurlex` (ls-v1, prompt v1 -- the traces it was run on) plus events at each
# candidate's first naming in the reasoning, the clinical definition's site; `eurlex` itself is unchanged.
EURLEX_T = LabelSetTask(LabelSetConfig(name="eurlex_t", cand_header="CANDIDATE EUROVOC CONCEPTS\n\n", doc_header="DOCUMENT\n\n", final_header="Final concepts:",
                                       instructions=EURLEX_INSTR, prompt_version="v1", p2c_rule="taxonomy", item_noun="concept", adapter="ls-v1+trace",
                                       trace_site=True))
EURLEX_TO = LabelSetTask(LabelSetConfig(name="eurlex_to", cand_header="CANDIDATE EUROVOC CONCEPTS\n\n", doc_header="DOCUMENT\n\n", final_header="Final concepts:",
                                        instructions=EURLEX_INSTR, prompt_version="v1", p2c_rule="taxonomy", item_noun="concept", adapter="ls-v1+trace-only",
                                        trace_site=True, trace_only=True))
# eurlex_to_r1 (2026-10-27, the declared revision of the first-naming extractor after the A1 audit of eurlex_to on b1, record
# §4.9 (g) / §6.5): a concept quoted with punctuation inside the closing quote ("cereals.", 'fishery management,') is a naming --
# under ls-v1 it read as bare, so the event fell on a later naming. Everything else is eurlex_to's; eurlex_to is unchanged (its
# outputs are read with it).
EURLEX_TO_R1 = LabelSetTask(LabelSetConfig(name="eurlex_to_r1", cand_header="CANDIDATE EUROVOC CONCEPTS\n\n", doc_header="DOCUMENT\n\n",
                                           final_header="Final concepts:", instructions=EURLEX_INSTR, prompt_version="v1", p2c_rule="taxonomy",
                                           item_noun="concept", adapter="ls-v1+trace-only+r1", trace_site=True, trace_only=True, quote_punct=True))
