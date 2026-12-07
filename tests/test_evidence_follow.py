"""The CodiEsp evidence-follow reader (scripts/dt005/codiesp/evidence_follow.py) on a synthetic raw layout: quoted / paraphrased /
neither by the frozen rule, the three groups, the chance control's pairing, invalid answers skipped."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt005" / "codiesp"))
import codiesp_io as io                                                  # noqa: E402
import evidence_follow as ef                                             # noqa: E402


def _raw(tmp):
    d = Path(tmp) / "raw" / io.REL / "dev"; (d / "text_files").mkdir(parents=True)
    texts = {"docA": "Paciente con fiebre alta y tos persistente. Radiografía con infiltrado basal.",
             "docB": "Varón con estenosis en la unión pieloureteral derecha y dolor lumbar."}
    for k, v in texts.items():
        (d / "text_files" / f"{k}.txt").write_text(v, encoding="utf-8")
    a = texts["docA"]; b = texts["docB"]
    rows = [("docA", "DIAGNOSTICO", "r50.9", "fiebre alta", f"{a.index('fiebre alta')} {a.index('fiebre alta') + len('fiebre alta')}"),
            ("docA", "DIAGNOSTICO", "j18.9", "infiltrado basal", f"{a.index('infiltrado basal')} {a.index('infiltrado basal') + 16}"),
            ("docA", "PROCEDIMIENTO", "bw03zzz", "radiografía", "0 1"),
            ("docB", "DIAGNOSTICO", "q62.11", "estenosis en la unión pieloureteral derecha", "0 5"),
            ("docB", "DIAGNOSTICO", "r50.9", "fiebre", "0 1")]
    (d / "devX.tsv").write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    return Path(tmp) / "raw"


def _run(tmp, records):
    data = Path(tmp) / "screen"; run = Path(tmp) / "run"; data.mkdir(); (run / "examples").mkdir(parents=True)
    with open(data / "manifest.jsonl", "w") as fh:
        for ex, doc, gold, pred, valid, trace in records:
            fh.write(json.dumps({"example_id": ex, "source_id": doc, "gold": {"codes": gold}}) + "\n")
            e = run / "examples" / ex; e.mkdir()
            (e / "record.json").write_text(json.dumps({"example_id": ex, "source_id": doc, "gold": {"codes": gold}, "pred": pred, "answer_valid": valid}))
            (e / "trace.txt").write_text(trace, encoding="utf-8")
    return data, run


def test_classify_rule():
    rn = ef.norm("<think>La FIEBRE ALTA y la tos. Unión pieloureteral con estenosis derecha.</think>")
    rt = ef.content_tokens(rn)
    assert ef.classify(["fiebre alta"], rn, rt) == "quoted"                      # verbatim after case-fold
    assert ef.classify(["Fiébre álta"], rn, rt) == "quoted"                       # accents stripped on both sides
    assert ef.classify(["estenosis en la unión pieloureteral derecha"], rn, rt) == "paraphrased"   # 4/4 content tokens, not verbatim
    assert ef.classify(["infiltrado basal"], rn, rt) == "neither"
    assert ef.classify(["la de"], rn, rt) == "neither"                            # no content token: cannot paraphrase


def test_reader_groups_and_controls():
    with tempfile.TemporaryDirectory() as tmp:
        raw = _raw(tmp)
        ev = ef.evidence_index(raw, "dev")
        assert ("docA", "BW03ZZZ") not in ev and ev[("docA", "R50.9")] == ["fiebre alta"]
        assert ev[("docB", "Q62.11")][0].startswith("estenosis") and len(ev[("docB", "Q62.11")]) == 2   # term + the offset span
        recs = [("ex0", "docA", ["R50.9", "J18.9"], ["R50.9", "Q62.11"], True,
                 "<think>Hay fiebre alta; la unión pieloureteral muestra estenosis derecha.</think>[\"R50.9\", \"Q62.11\"]"),
                ("ex1", "docB", ["Q62.11"], [], False, "<think>sin cerrar")]
        data, run = _run(tmp, recs); out = Path(tmp) / "out.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/dt005/codiesp/evidence_follow.py"), "--raw", str(raw), "--data", str(data),
                        "--run", str(run), "--out", str(out)], check=True, capture_output=True)
        o = json.loads(out.read_text())
        assert o["n_used"] == 1 and o["n_invalid_answer"] == 1
        g = o["groups"]
        assert g["emitted_gold"]["counts"] == {"quoted": 1, "paraphrased": 0, "neither": 0, "n": 1}                   # R50.9 quoted
        assert g["unemitted_gold"]["counts"] == {"quoted": 0, "paraphrased": 0, "neither": 1, "n": 1}                 # J18.9 not emitted, evidence absent
        assert g["emitted_nongold_chance"]["counts"] == {"quoted": 0, "paraphrased": 1, "neither": 0, "n": 1}     # Q62.11 paired with docB's evidence
        assert g["emitted_gold"]["quoted"]["rate"] == 1.0 and g["emitted_gold"]["quoted"]["n_pairs"] == 1
