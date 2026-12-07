"""The ICD-10-CM coding task as a registry entry: every function delegates to the module that implemented it for
DT-000…DT-003, with the same arguments, so the registered path is the existing path (tests/test_task_icd_regression.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .. import mech as M
from .. import targets as TG
from ..buckets import build_buckets as _build_buckets
from ..events import CODE_RE, Inventory, extract_events as _extract_events
from ..metrics import set_prf
from ..prompts import build_prompt as _build_prompt, spans_from_prompt as _spans_from_prompt
from .base import TaskSpec

SPEC = TaskSpec(name="icd", event_kinds=("P1", "P2", "P2C"), pool_kinds=("P1", "P2", "P2C"), loss_phases=("P1", "P2"),
                has_locus=True, phase_of=dict(TG.PHASE_OF), pool_of=dict(TG.POOL_OF), primary_metric_key="micro_f1",
                validity_key="answer_valid_rate", locus_suffix="\nThe ICD-10-CM code for this is", gold_kind="codes")

COMPATIBLE = {"P1": ("P1",), "P2": ("P2", "P2C"), "P2C": ("P2", "P2C")}     # knockin_bins' table, unchanged


def _parse_answer_fn():
    """pilot_teacher_mimic.parse_answer lives in scripts/ (the teacher runner); imported lazily so src/ stays importable
    without it and the registered function IS the one every evaluator used."""
    here = Path(__file__).resolve().parents[3] / "scripts"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from pilot_teacher_mimic import parse_answer
    return parse_answer


class _ICD:
    spec = SPEC

    @staticmethod
    def build_prompt(example):
        return _build_prompt(example["inventory"], example["note"])

    @staticmethod
    def spans_from_prompt(prompt):
        return _spans_from_prompt(prompt)

    @staticmethod
    def build_buckets(prompt, trace, prompt_offset=0):
        return _build_buckets(prompt, trace, prompt_offset)

    @staticmethod
    def valid_set(data_dir):
        return {c for c, _ in json.loads((Path(data_dir) / "inventory.json").read_text())}

    @staticmethod
    def load_inventory(data_dir, tok, mode="char", inventory_path=None):
        p = Path(inventory_path) if inventory_path else Path(data_dir) / "inventory.json"
        return Inventory([c for c, _ in json.loads(p.read_text())], tok, mode=mode)

    @staticmethod
    def example_context(inv, example_id):
        return inv

    @staticmethod
    def extract_events(trace, tok, inv, gold, seed=0, example_id=None, n_null=None):
        kw = {} if n_null is None else {"n_null": n_null}
        return _extract_events(trace, tok, inv, gold, seed=seed, **kw)

    @staticmethod
    def teacher_events(events, offsets, text_offset, buckets, text, ctx=None):
        return M.teacher_events(events, offsets, text_offset, buckets, text)

    @staticmethod
    def parse_answer(text, valid, thinking=True, truncated=False):
        return _parse_answer_fn()(text, valid, thinking=thinking, truncated=truncated)

    @staticmethod
    def score_example(pred, gold):
        return set_prf(pred, gold)

    @staticmethod
    def aggregate(rows):
        raise NotImplementedError("eval_student.py keeps its own ICD aggregation (micro / macro / ranking metrics)")

    @staticmethod
    def probe_stats(txt, mode="answer"):
        codes = CODE_RE.findall(txt)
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
        if d.kind not in COMPATIBLE[e.kind] or d.target_id == e.target_id:
            return False
        if e.kind == "P1" and d.code[:1] == e.code[:1]:
            return False
        return True

    @staticmethod
    def classify_ab(pred, A, B):
        a, b = A in pred, B in pred
        return "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"


TASK = _ICD()
