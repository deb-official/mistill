"""The task interface. A Task is a plain object with a `spec` and the functions below; both tasks are module-level
singletons (`icd.TASK`, `musique.TASK`). Three concepts are kept apart on purpose (review R5): `event_kinds` is what the
extractor emits (besides the NULL calibration events), `pool_kinds` is which head pools are loaded from a head-set file
(plus the optional locus pool), `loss_phases` is what the loss sums over, with `phase_of(kind)` / `pool_of(kind)` the maps
between them. A task without a P1 phase declares none, and nothing downstream assumes one."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    event_kinds: tuple           # emitted by extract_events (NULL excluded)
    pool_kinds: tuple            # head pools read from head_sets_contrast.json
    loss_phases: tuple           # phases mech_loss sums over
    has_locus: bool              # the P1 prose-locus window + its pool
    phase_of: dict               # kind -> phase
    pool_of: dict                # kind -> pool kind
    primary_metric_key: str      # the selection metric in metrics.json
    validity_key: str            # the validity rate in metrics.json
    locus_suffix: str | None     # attribute_heads --mode locus; None = no locus mode
    gold_kind: str               # "codes" (list) | "answer" ({answer, aliases})

    @property
    def all_kinds(self):
        return tuple(self.event_kinds) + ("NULL",)


class Task:
    """Documentation of the interface; the concrete tasks are modules exposing the same names on a `TASK` object."""
    spec: TaskSpec

    def build_prompt(self, example): ...                     # -> (prompt, spans)
    def spans_from_prompt(self, prompt): ...                 # -> spans
    def build_buckets(self, prompt, trace, prompt_offset=0): ...
    def valid_set(self, data_dir): ...                       # the parser's valid set (ICD: inventory codes; QA: None)
    def load_inventory(self, data_dir, tok, mode="char"): ... # the extractor's object (ICD: Inventory; QA: CandidateStore)
    def example_context(self, inv, example_id): ...          # per-example extractor context (QA: that example's candidates)
    def extract_events(self, trace, tok, inv, gold, seed=0, example_id=None): ...   # -> (events, summary)
    def teacher_events(self, events, offsets, text_offset, buckets, text, ctx=None): ...   # -> [mech.MechEvent]
    def parse_answer(self, text, valid, thinking=True, truncated=False): ...        # -> (pred, ok)
    def score_example(self, pred, gold): ...                 # per-example, unrounded
    def aggregate(self, rows): ...                           # metrics.json fields from the per-example rows
    def probe_stats(self, txt, mode="answer"): ...           # generation-probe statistics (no text)
    def donor_compatible(self, e, d): ...                    # knock-in: may d's context corrupt e?
    def classify_ab(self, pred, A, B): ...                   # evidence-pair A / B / both / neither
