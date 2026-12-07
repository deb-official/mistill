"""DT-004 Stage 5: train_student.load_corpus keeps the examples listed in <mech_targets>/no_events.json (L_CoT only) and still drops an
example whose mech file is missing for any other reason (an unfinished target pass). Needs torch. Run: python tests/test_dt004_corpus.py"""
import json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from train_student import load_corpus   # noqa: E402


def _fixture(d):
    data, tr, tg, mech = d / "data", d / "traces", d / "tg", d / "mech"
    for p in (data, tg, mech):
        p.mkdir()
    ids = ["e1", "e2", "e3", "e4"]
    (data / "manifest.jsonl").write_text("".join(json.dumps({"example_id": e, "split": "train"}) + "\n" for e in ids))
    for e in ids:
        (tr / "examples" / e).mkdir(parents=True)
        (tr / "examples" / e / "record.json").write_text(json.dumps({"answer_valid": True, "think_closed": True}))
        (tg / f"{e}.pt").write_text("x")
    (mech / "e1.mech.pt").write_text("x"); (mech / "e3.mech.pt").write_text("x")      # e2: no events; e4: not yet written
    return data, tr, tg, mech


def test_no_events_kept_unfinished_dropped():
    with tempfile.TemporaryDirectory() as t:
        data, tr, tg, mech = _fixture(Path(t))
        assert [i["example_id"] for i in load_corpus(data, tr, tg, "train", mech_targets=str(mech))] == ["e1", "e3"]
        (mech / "no_events.json").write_text(json.dumps({"ids": ["e2"]}))
        assert [i["example_id"] for i in load_corpus(data, tr, tg, "train", mech_targets=str(mech))] == ["e1", "e2", "e3"]
        assert [i["example_id"] for i in load_corpus(data, tr, tg, "train")] == ["e1", "e2", "e3", "e4"]   # CoT-KD: every target


if __name__ == "__main__":
    test_no_events_kept_unfinished_dropped(); print("ok")
