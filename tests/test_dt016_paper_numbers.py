import json

import pytest

from scripts.dt016 import paper_numbers as P


def test_sanitize_removes_cluster_paths_and_rejects_note_ids():
    source = {"lock": {"artifacts": "/work/private", "audit": "/scratch/private", "reader_sha256": "abc"}, "contrasts": {}}
    public = P.sanitized(source)
    text = json.dumps(public)
    assert "/work/" not in text and "/scratch/" not in text
    assert public["lock"]["reader_sha256"] == "abc"
    assert source["lock"]["artifacts"] == "/work/private"
    P.assert_public_text(text)
    assert P.fnum(-0.03) == "\\ensuremath{-}0.030"
    assert P.fnum(-0.03, latex=False) == "-0.030"
    with pytest.raises(SystemExit, match="private path or identifier"):
        P.assert_public_text("mimic_001_nodx")
