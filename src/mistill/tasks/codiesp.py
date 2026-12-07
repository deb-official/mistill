"""CodiEsp-D (CIE-10-ES diagnosis coding of Spanish clinical case reports) as a registry task for the DT-006 step-2 screen
(PLAN/DT-006-CODIESP.md §4; development only, nothing here is a paper claim). Public data (Zenodo 3837305, CC BY 4.0).

The task is the clinical one with a public corpus: the same decision events (`events.py`, the paper's definition verbatim --
P1 the chapter letter, P2 each later character against the inventory's other continuations, P2C the first differing character
against a same-3-character-category sibling the trace named EARLIER, NULL calibration positions), the same donor rule
(P2 <-> P2C), the same parser (the last JSON list after </think>, filtered to the inventory) and scorer (set P / R / F1,
micro-F1 pooled). What differs from `tasks/icd.py`:

  * codes are UPPERCASED at every boundary (the release's TSVs carry them lowercase, `q62.11`; CIE-10-ES has the ICD-10-CM
    shape, so `events.CODE_RE` applies unchanged). Gold, inventory, candidates and parsed predictions are all uppercase.
    Lowercase code mentions in a trace are NOT events (counted in the summary as a diagnostic).
  * the prompt is the adapter's own (prompts.py untouched): a per-document CANDIDATE block (code + Spanish description, the
    retriever's top-K plus category completion, rendered by scripts/dt005/render_screen.py), the Spanish case text under a
    DOCUMENT header, English instructions at the end; spans / buckets are the adapter's (cand / line / desc / doc / instr).
  * every event carries a site: "final" when the code sits after the closing </think> (the JSON answer), "trace" otherwise, so the
    DT-005 gate scripts' `--site trace` selects the reasoning's first mentions (the clinical definition's site) as they do for
    the label-set and programming adapters. NULL events keep site "" (the baseline, as in those adapters).
  * the DT-005 screen hooks: `degenerate`, a dict-returning `score_example`, `aggregate`, `.cfg`, `relation`, `namings`.

The candidate context (`example_context`) is a list of candidate dicts {surface, desc, rank, score, completed} that also carries
the events Inventory (`.inventory`); the extractor uses the inventory (the clinical events are defined against the whole
inventory, not the shortlist), the read-back / audit scripts iterate the candidates."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .. import mech as M
from .. import targets as TG
from ..buckets import Bucket, NOTE_WINDOW, _sentences, _windows
from ..events import CODE_RE, Inventory, encode_with_offsets, extract_events as _extract_events
from .base import TaskSpec

ADAPTER_VERSION = "codiesp-v1"
MAX_CODES = 60                        # a prediction of >= this many codes is list-generation collapse (the ICD canary's 156)
SEP = " — "
_LOWER_CODE_RE = re.compile(r"\b([a-tv-z][0-9][0-9a-z](?:\.[0-9a-z]{1,4})?)\b")
_JSON_LIST_RE = re.compile(r"\[[^\[\]]*\]")
_ENV_INVENTORY = "CODIESP_INVENTORY"  # a path to inventory.json: the parser's valid set when the caller passes none (pack_screen.py)

COMPATIBLE = {"P1": ("P1",), "P2": ("P2", "P2C"), "P2C": ("P2", "P2C")}     # knockin_bins' clinical table, unchanged

INSTRUCTIONS = {"v1": ("INSTRUCTIONS\nYou are an expert clinical coder. Assign CIE-10-ES diagnosis codes (the Spanish edition of ICD-10-CM) "
                       "to the Spanish clinical case above, choosing only from the candidate codes listed at the top. Work through the "
                       "candidates: first narrow to the clinically plausible categories, then decide among the specific codes in each "
                       "category. Reason step by step, then return your final answer as a JSON list of code strings, e.g. "
                       "[\"I50.9\", \"E11.9\"], and write nothing after the list.")}


@dataclass(frozen=True)
class CodiespConfig:
    name: str
    cand_header: str
    doc_header: str
    instructions: dict
    prompt_version: str
    adapter: str = ADAPTER_VERSION


def norm_code(c):
    return str(c).strip().upper()


def gold_codes(gold):
    """Gold as uppercase codes from a list or a manifest dict ({codes} or {titles}; render_screen writes both, the same list)."""
    if gold is None:
        return []
    if isinstance(gold, dict):
        return [norm_code(c) for c in (gold.get("codes") or gold.get("titles") or [])]
    return [norm_code(c) for c in gold]


def _surface(x):
    return norm_code(x["surface"] if isinstance(x, dict) else x[0] if isinstance(x, (list, tuple)) else x)


class CodiespContext(list):
    """The per-example candidate dicts (the shortlist as rendered), carrying the events Inventory."""

    def __init__(self, cands, inventory):
        super().__init__(cands)
        self.inventory = inventory


class CodiespStore:
    """`<data>/inventory.json` ([[code, desc], ...]) -> the events Inventory; `<data>/candidates.json` -> per-example candidates."""

    def __init__(self, data_dir, tok, mode="char", inventory_path=None):
        data_dir = Path(data_dir)
        p = Path(inventory_path) if inventory_path else data_dir / "inventory.json"
        rows = json.loads(p.read_text())
        self.desc = {norm_code(c): d for c, d in rows}
        self.inventory = Inventory(list(self.desc), tok, mode=mode)
        self.examples = {}
        cp = data_dir / "candidates.json"
        if cp.exists():
            self.examples = json.loads(cp.read_text()).get("examples", {})

    def for_example(self, example_id):
        cands = self.examples.get(example_id)
        if cands is None:                                           # no rendered shortlist: every inventory code is a candidate
            cands = [{"surface": c, "desc": self.desc[c], "rank": None, "score": None, "completed": False} for c in self.inventory.codes]
        return CodiespContext([dict(c, surface=norm_code(c["surface"])) for c in cands], self.inventory)


def _inventory_of(ctx):
    if isinstance(ctx, Inventory):
        return ctx
    inv = getattr(ctx, "inventory", None)
    if inv is None:
        raise TypeError("codiesp.extract_events needs an events.Inventory or a CodiespContext (task.example_context)")
    return inv


class CodiespTask:
    def __init__(self, cfg: CodiespConfig):
        self.cfg = cfg
        self.spec = TaskSpec(name=cfg.name, event_kinds=("P1", "P2", "P2C"), pool_kinds=("P1", "P2", "P2C"), loss_phases=("P2",),   # P2 only: no locus sets exist for this
                             # teacher (gate 1 ranks contrast sets), so a P1 phase target has no pool (KeyError "locus", prep 1592837 2026-10-30); the pilot
                             # supervises --phases p2 (P2 + P2C events) as the programming pilot did; extraction and the screen readers are untouched
                            
                             has_locus=False, phase_of=dict(TG.PHASE_OF), pool_of=dict(TG.POOL_OF), primary_metric_key="micro_f1",
                             validity_key="answer_valid_rate", locus_suffix=None, gold_kind="codes")
        self.instruction = cfg.instructions[cfg.prompt_version]
        self._env_valid = None

    # ------------------------------------------------------------------ prompt, spans, buckets
    def build_prompt(self, example):
        """example = {"candidates": [[code, desc], ...] | [{surface, desc}, ...] (shown in the given order -- the renderer's seeded
        shuffle, as the clinical shortlist), "document": str, optional "prompt_version"} -> (prompt, spans). Spans per code: cand =
        line = the whole candidate line (code + description: the clinical line bucket, what the read-back marks as the candidate's
        tokens -- DIAG-001: the description carries the attention, not the code string), code = the code string, desc = the
        description; doc; instr."""
        instruction = self.cfg.instructions[example.get("prompt_version") or self.cfg.prompt_version]
        parts, pos = [self.cfg.cand_header], len(self.cfg.cand_header)
        spans = {"cand": {}, "code": {}, "desc": {}, "line": {}}
        for c in example["candidates"]:
            code = _surface(c); desc = (c.get("desc", "") if isinstance(c, dict) else c[1] if isinstance(c, (list, tuple)) and len(c) > 1 else "") or ""
            desc = " ".join(str(desc).split())
            line = f"{code}{SEP}{desc}\n"
            spans["code"][code] = [pos, pos + len(code)]
            spans["desc"][code] = [pos + len(code) + len(SEP), pos + len(line) - 1]
            spans["line"][code] = [pos, pos + len(line) - 1]
            spans["cand"][code] = spans["line"][code]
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
        spans = {"cand": {}, "code": {}, "desc": {}, "line": {}, "doc": [d0, i0 - 2], "instr": [i0, i0 + len(ins)]}
        pos = len(self.cfg.cand_header)
        for line in prompt[pos:d0 - len(self.cfg.doc_header) - 1].splitlines(keepends=True):
            s = line.rstrip("\n")
            if SEP in s:
                code = s.split(SEP, 1)[0]
                spans["code"][code] = [pos, pos + len(code)]
                spans["desc"][code] = [pos + len(code) + len(SEP), pos + len(s)]
                spans["line"][code] = [pos, pos + len(s)]
                spans["cand"][code] = spans["line"][code]
            pos += len(line)
        return spans

    def build_buckets(self, prompt, trace, prompt_offset=0):
        """header | line:<code> (code + description, the read side's blk_* units) | note:<i> (NOTE_WINDOW-word windows of the case
        text) | instr | trace:<i> (sentences) | other -- the clinical layout, so mech.teacher_events reads it unchanged."""
        sp = self.spans_from_prompt(prompt)
        b = [Bucket("other", "other", -1, -1), Bucket("header", "header", 0, len(self.cfg.cand_header))]
        for code, (s, e) in sorted(sp["line"].items(), key=lambda kv: kv[1][0]):
            b.append(Bucket(f"line:{code}", "line", s, e, code))
        s, e = sp["doc"]
        b += _windows(prompt[s:e], s, "note", NOTE_WINDOW)
        i0, i1 = sp["instr"]; b.append(Bucket("instr", "instr", i0, i1))
        b += _sentences(trace, len(prompt), "trace")
        if prompt_offset:
            for x in b[1:]:
                x.start += prompt_offset; x.end += prompt_offset
        return b

    # ------------------------------------------------------------------ inventory
    @staticmethod
    def valid_set(data_dir):
        return {norm_code(c) for c, _ in json.loads((Path(data_dir) / "inventory.json").read_text())}

    @staticmethod
    def load_inventory(data_dir, tok, mode="char", inventory_path=None):
        return CodiespStore(data_dir, tok, mode=mode, inventory_path=inventory_path)

    @staticmethod
    def example_context(inv, example_id):
        return inv.for_example(example_id)

    # ------------------------------------------------------------------ parsing and scoring
    def _valid(self, code, valid):
        """valid = the caller's set (eval scripts: task.valid_set(data)); None = $CODIESP_INVENTORY's codes (pack_screen.py passes
        None), else the code's SHAPE only (CODE_RE) -- said once on stderr, since inventory filtering is the clinical parser's rule."""
        if valid is not None:
            return code in valid
        if self._env_valid is None:
            p = os.environ.get(_ENV_INVENTORY, "")
            if p:
                self._env_valid = {norm_code(c) for c, _ in json.loads(Path(p).read_text())}
            else:
                self._env_valid = set()
                print(f"[codiesp] parse_answer: no valid set given and ${_ENV_INVENTORY} unset -- filtering by code shape only", file=sys.stderr)
        return code in self._env_valid if self._env_valid else bool(CODE_RE.fullmatch(code))

    def parse_answer(self, text, valid=None, thinking=True, truncated=False):
        """The clinical parser (scripts/pilot_teacher_mimic.parse_answer) with uppercasing: a truncated generation or an unclosed
        reasoning block is invalid; after </think> the answer is the last JSON list in the tail, else the codes mentioned in the
        tail; without a reasoning block an explicit JSON list anywhere, never scraped codes. Codes are uppercased, de-duplicated in
        order and filtered to the valid set (see _valid)."""
        if truncated:
            return [], False
        if "</think>" in text:
            tail = text.rsplit("</think>", 1)[-1]
        elif "<think>" in text:
            return [], False
        else:
            tail = None
        src = tail if tail is not None else text
        for m in reversed(_JSON_LIST_RE.findall(src)):
            try:
                got = json.loads(m)
            except json.JSONDecodeError:
                continue
            codes = [norm_code(c) for c in got if isinstance(c, str) and str(c).strip()]
            if codes:
                return [c for c in dict.fromkeys(codes) if self._valid(c, valid)], True
        if tail is None:
            return [], False
        return [c for c in dict.fromkeys(CODE_RE.findall(tail.upper())) if self._valid(c, valid)], True

    @staticmethod
    def degenerate(pred, n_gen, cap):
        return bool((n_gen is not None and cap and int(n_gen) >= int(cap)) or len(pred) >= MAX_CODES)

    @staticmethod
    def score_example(pred, gold):
        p = {norm_code(x) for x in (pred or [])}; g = set(gold_codes(gold))
        tp = len(p & g)
        prec = tp / len(p) if p else 0.0; rec = tp / len(g) if g else 0.0
        return {"tp": tp, "n_pred": len(p), "n_gold": len(g), "precision": prec, "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}

    def aggregate(self, rows):
        """Pooled micro-F1 and the sample mean F1 over EVERY input (an invalid output = an empty prediction)."""
        n = len(rows)
        sc = [self.score_example(r["pred"] if r.get("answer_valid") else [], r["gold"]) for r in rows]
        tp = sum(s["tp"] for s in sc); npred = sum(s["n_pred"] for s in sc); ngold = sum(s["n_gold"] for s in sc)
        mp = tp / npred if npred else 0.0; mr = tp / ngold if ngold else 0.0
        return {"n": n, "micro_precision": mp, "micro_recall": mr, "micro_f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
                "sample_f1": sum(s["f1"] for s in sc) / n if n else 0.0, "answer_valid_rate": sum(bool(r.get("answer_valid")) for r in rows) / n if n else 0.0,
                "hit_cap_rate": sum(bool(r.get("hit_cap")) for r in rows) / n if n else 0.0, "mean_pred": npred / n if n else 0.0,
                "mean_gen_tokens": sum(r.get("n_gen_tokens", 0) for r in rows) / n if n else 0.0,
                "per_instance": {"f1": [s["f1"] for s in sc], "tp": [s["tp"] for s in sc], "n_pred": [s["n_pred"] for s in sc], "n_gold": [s["n_gold"] for s in sc]}}

    # ------------------------------------------------------------------ events
    @staticmethod
    def relation(a, b):
        """a (emitted) vs b (the alternative), codes or candidate dicts: the same 3-character category -> "sibling"; one a prefix of
        the other within the category -> "broader" (b is a's broader code) / "narrower" (b is narrower than a); else None."""
        ca, cb = _surface(a), _surface(b)
        if ca == cb or ca[:3] != cb[:3]:
            return None
        if ca.startswith(cb):
            return "broader"
        if cb.startswith(ca):
            return "narrower"
        return "sibling"

    @staticmethod
    def namings(reasoning, cands):
        """Every occurrence of a candidate code (uppercase, CODE_RE) in the reasoning: [(start, end, ci, "code")] -- a code string
        is a naming wherever it appears (there is no bare / quoted distinction for codes)."""
        idx = {}
        for ci, c in enumerate(cands):
            idx.setdefault(_surface(c), ci)
        return [(m.start(1), m.end(1), idx[m.group(1)], "code") for m in CODE_RE.finditer(reasoning) if m.group(1) in idx]

    def extract_events(self, trace, tok, ctx, gold, seed=0, example_id=None, n_null=None):
        """The clinical extractor on the whole inventory, then the site tag per decision event (final = after the closing </think>)
        and the screen's summary fields (candidates named / rejected, P2C pairs with their relation and site, parse status)."""
        inv = _inventory_of(ctx)
        cands = list(ctx) if isinstance(ctx, list) else []
        g = gold_codes(gold)
        kw = {} if n_null is None else {"n_null": n_null}
        events, summary = _extract_events(trace, tok, inv, g, seed=seed, **kw)
        ids, offsets = encode_with_offsets(tok, trace)
        cut = trace.rindex("</think>") + len("</think>") if "</think>" in trace else len(trace)
        for e in events:
            if e.kind == "NULL":
                continue
            q1 = e.q + 1
            pos = offsets[q1][0] if q1 < len(offsets) else offsets[e.q][1]
            e.site = "final" if pos >= cut else "trace"
        reasoning = trace[:cut]
        pred, found = self.parse_answer(trace, set(inv.codes))
        cand_codes = {_surface(c) for c in cands}
        named = {m.group(1) for m in CODE_RE.finditer(reasoning) if m.group(1) in inv.codes}
        gs = set(g)
        pairs = [{"code": e.code, "sibling": e.sibling, "rel": self.relation(e.code, e.sibling), "site": e.site, "q": e.q, "repeat": e.repeat,
                  "code_gold": e.code in gs, "sibling_gold": e.sibling in gs} for e in events if e.kind == "P2C"]
        by = lambda k, s: sum(1 for e in events if e.kind == k and e.site == s)
        summary.update({"adapter": self.cfg.adapter, "task": self.cfg.name, "n_candidates": len(cands), "final_found": bool(found),
                        "n_items": len(pred), "n_matched": sum(1 for c in pred if c in cand_codes), "n_unmatched": sum(1 for c in pred if c not in cand_codes),
                        "n_named": len(named), "n_named_in_candidates": len(named & cand_codes), "naming_forms": {"code": len(self.namings(reasoning, cands))},
                        "n_named_rejected": len(named - set(pred)), "n_lowercase_code_mentions": sum(1 for m in _LOWER_CODE_RE.finditer(trace) if m.group(1).upper() in inv.codes),
                        "p2c_pairs": pairs, "P2_trace": by("P2", "trace"), "P2C_trace": by("P2C", "trace"), "P2_final": by("P2", "final"),
                        "P2C_final": by("P2C", "final"), "P1_trace": by("P1", "trace"), "final_events": sum(1 for e in events if e.site == "final"),
                        "surfaces": {_surface(c): [_surface(c)] for c in cands}})
        return events, summary

    @staticmethod
    def teacher_events(events, offsets, text_offset, buckets, text, ctx=None):
        return M.teacher_events(events, offsets, text_offset, buckets, text)

    # ------------------------------------------------------------------ probe, donors, A / B
    @staticmethod
    def probe_stats(txt, mode="answer"):
        codes = CODE_RE.findall(txt.upper())
        return {"n_codes": len(codes), "n_distinct": len(set(codes)),
                "frac_bare_category": round(sum("." not in c for c in codes) / max(len(codes), 1), 3),
                "think_closed": ("</think>" in txt) if mode != "answer" else True,
                "answer_list": txt.strip().startswith("[") and "]" in txt}

    @staticmethod
    def probe_summary(out):
        n = max(len(out), 1)
        return {"probe_n_notes": len(out),
                "probe_codes": round(sum(o["n_codes"] for o in out) / n, 1),
                "probe_distinct": round(sum(o["n_distinct"] for o in out) / n, 1),
                "probe_bare_category": round(sum(o["frac_bare_category"] for o in out) / n, 3),
                "probe_think_closed": round(sum(bool(o["think_closed"]) for o in out) / n, 2),
                "probe_answer_list": round(sum(bool(o["answer_list"]) for o in out) / n, 2),
                "probe_new_tokens": round(sum(o["n_new"] for o in out) / n, 1)}

    @staticmethod
    def donor_compatible(e, d):
        """The clinical rule (knockin_bins' table): P2 <-> P2C donors, never the same target; a P1 donor must start with another letter."""
        if d.kind not in COMPATIBLE[e.kind] or d.target_id == e.target_id:
            return False
        if e.kind == "P1" and d.code[:1] == e.code[:1]:
            return False
        return True

    @staticmethod
    def classify_ab(pred, A, B):
        p = {norm_code(x) for x in pred}
        a, b = norm_code(A) in p, norm_code(B) in p
        return "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"


TASK = CodiespTask(CodiespConfig(name="codiesp", cand_header="CANDIDATE CIE-10-ES DIAGNOSIS CODES\n\n", doc_header="DOCUMENT\n\n",
                                 instructions=INSTRUCTIONS, prompt_version="v1"))
