"""The ICD task registry entry is behaviour-identical to the direct calls it wraps (DT-004 E15 / review S3): prompt, spans,
buckets, inventory, events, the teacher's event spans, the plan rows and keys (with the task's phase / pool maps), the
answer parser (the same function object), the generation-probe statistics (equal to the trainer's former inline code), the
knock-in donor rule (equal to knockin_bins' former inline rule) and the A / B classifier (equal to ef_common's rule).
Run: python tests/test_task_icd_regression.py   (CPU; torch for the bucket / target layers)"""
import json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))
from _toktoys import CharTok                                     # noqa: E402
from mistill import mech as M                                    # noqa: E402
from mistill import targets as TG                                # noqa: E402
from mistill.buckets import build_buckets                        # noqa: E402
from mistill.events import CODE_RE, Inventory, events_to_records, extract_events   # noqa: E402
from mistill.prompts import build_prompt, spans_from_prompt      # noqa: E402
from mistill.tasks import get_task                               # noqa: E402
from pilot_teacher_mimic import parse_answer                     # noqa: E402

T = get_task("icd")
INV = [("N18.9", "Chronic kidney disease, unspecified"), ("N18.1", "Chronic kidney disease, stage 1"),
       ("N17.0", "Acute kidney failure"), ("I50.9", "Heart failure, unspecified"), ("C54.1", "Malignant neoplasm of endometrium")]
NOTE = " ".join(f"word{j}" for j in range(70)) + " chronic kidney disease and heart failure"
TRACE = ("<think>\nFirst C54.1 is clear here. " + "x " * 30 + "Then N18.1 maybe, but N18.9 is right. " + "y " * 30
         + "Also I50.9. Finally N18.9 again.\n</think>\n[\"N18.9\", \"I50.9\"]")
tok = CharTok()


def test_spec():
    assert T.spec.event_kinds == ("P1", "P2", "P2C") and T.spec.pool_kinds == ("P1", "P2", "P2C") and T.spec.loss_phases == ("P1", "P2")
    assert T.spec.has_locus and T.spec.phase_of == TG.PHASE_OF and T.spec.pool_of == TG.POOL_OF
    assert T.spec.primary_metric_key == "micro_f1" and T.spec.locus_suffix == "\nThe ICD-10-CM code for this is"


def test_prompt_spans_buckets():
    p1, s1 = build_prompt(INV, NOTE); p2, s2 = T.build_prompt({"inventory": INV, "note": NOTE})
    assert p1 == p2 and s1 == s2
    assert spans_from_prompt(p1) == T.spans_from_prompt(p1)
    assert build_buckets(p1, TRACE) == T.build_buckets(p1, TRACE) and build_buckets(p1, TRACE, 7) == T.build_buckets(p1, TRACE, 7)


def test_inventory_events_plan():
    d = Path(tempfile.mkdtemp()); (d / "inventory.json").write_text(json.dumps(INV))
    inv_a = Inventory([c for c, _ in INV], tok); inv_b = T.load_inventory(d, tok)
    assert inv_a.codes == inv_b.codes and inv_a.letter_ids == inv_b.letter_ids and inv_a.next_chars == inv_b.next_chars
    assert T.example_context(inv_b, "ex") is inv_b
    ev_a, su_a = extract_events(TRACE, tok, inv_a, ["N18.9", "I50.9"], seed=3)
    ev_b, su_b = T.extract_events(TRACE, tok, inv_b, ["N18.9", "I50.9"], seed=3, example_id="ex")
    assert events_to_records(ev_a) == events_to_records(ev_b) and su_a == su_b and len(ev_a) > 5
    prompt, _ = build_prompt(INV, NOTE)
    enc = tok.encode(TRACE); offs = enc.offsets
    buckets = build_buckets(prompt, TRACE)
    me_a = M.teacher_events(ev_a, offs, len(prompt), buckets, prompt + TRACE)
    me_b = T.teacher_events(ev_b, offs, len(prompt), buckets, prompt + TRACE, ctx=su_b)
    assert me_a == me_b and me_a
    # the plan with the task's maps == the plan with the module defaults
    full = prompt + TRACE
    coff = [(a, b) for a, b in tok.encode(full).offsets]
    lo = len(tok.encode(prompt).ids)
    pa = TG.build_plan(me_a, coff, text=full, window=3, lo=lo)
    pb = TG.build_plan(me_b, coff, text=full, window=3, lo=lo, phases=T.spec.loss_phases, phase_of=T.spec.phase_of, pool_of=T.spec.pool_of)
    assert pa.events == pb.events and {k: [(r.pos, r.pool, r.ev, r.w) for r in v] for k, v in pa.rows.items()} == {k: [(r.pos, r.pool, r.ev, r.w) for r in v] for k, v in pb.rows.items()}
    assert pa.rows["P1"] and pa.rows["P2"]
    assert TG.row_keys(pa, "P2") == TG.row_keys(pb, "P2")


def test_parser_probe_donor_classify():
    valid = {c for c, _ in INV}
    for txt, tr in ((TRACE, False), ("<think>\nunfinished", False), ("[\"I50.9\", \"X99.9\"]", False), (TRACE, True)):
        assert T.parse_answer(txt, valid, truncated=tr) == parse_answer(txt, valid, truncated=tr)
    # the probe statistics equal the trainer's former inline computation
    for txt, mode in ((TRACE, "trace"), ("[\"N18.9\", \"N18\"] and I50", "answer"), ("", "answer")):
        codes = CODE_RE.findall(txt)
        old = {"n_codes": len(codes), "n_distinct": len(set(codes)), "frac_bare_category": round(sum("." not in c for c in codes) / max(len(codes), 1), 3),
               "think_closed": ("</think>" in txt) if mode != "answer" else True, "answer_list": txt.strip().startswith("[") and "]" in txt}
        assert T.probe_stats(txt, mode) == old
    out = [{"n_new": 5, "chars": 10, **T.probe_stats(TRACE, "trace")}, {"n_new": 7, "chars": 3, **T.probe_stats("[\"N18.9\"]", "answer")}]
    n = 2
    old_sum = {"probe_n_notes": 2, "probe_codes": round(sum(o["n_codes"] for o in out) / n, 1), "probe_distinct": round(sum(o["n_distinct"] for o in out) / n, 1),
               "probe_bare_category": round(sum(o["frac_bare_category"] for o in out) / n, 3), "probe_think_closed": round(sum(bool(o["think_closed"]) for o in out) / n, 2),
               "probe_answer_list": round(sum(bool(o["answer_list"]) for o in out) / n, 2), "probe_new_tokens": round(sum(o["n_new"] for o in out) / n, 1)}
    assert T.probe_summary(out) == old_sum
    # donor rule == knockin_bins' former inline rule
    from mistill.events import Event
    COMPAT = {"P1": ("P1",), "P2": ("P2", "P2C"), "P2C": ("P2", "P2C")}
    evs = [Event("P1", 5, 10, [11], "N18.9"), Event("P1", 9, 12, [10], "I50.9"), Event("P1", 9, 12, [10], "N17.0"), Event("P2", 7, 20, [21], "N18.9", char_index=2),
           Event("P2C", 8, 22, [23], "N18.1", char_index=4), Event("P2", 3, 20, [25], "C54.1", char_index=2), Event("P2C", 2, 30, [31], "I50.9", char_index=1)]
    for e in evs:
        for d in evs:
            old = not (d.kind not in COMPAT[e.kind] or d.target_id == e.target_id) and not (e.kind == "P1" and d.code[:1] == e.code[:1])
            assert T.donor_compatible(e, d) == old, (e, d)
    for pred, A, B, cat in ((["N18.9"], "N18.9", "N18.1", "A_only"), (["N18.1"], "N18.9", "N18.1", "B_only"), (["N18.9", "N18.1"], "N18.9", "N18.1", "both"), ([], "N18.9", "N18.1", "neither")):
        assert T.classify_ab(pred, A, B) == cat


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
