"""render_screen.codiesp_rows --lang (DT-006 §6c item 3, the language axis): on a synthetic raw tree with text_files (es) and
text_files_en, `--lang en` reads the English text and labels the manifest row `language: en`, while the shortlist (from --ranking, the
Spanish ranking) is IDENTICAL to the Spanish render's -- same candidates, same order, same gold; the default stays es; a missing
English tree fails loudly. mistill.tasks is stubbed as tests/test_codiesp_pilot_rank_train.py does (render_screen imports get_task
at module level). Synthetic ids, codes and text only. Run: .venv/bin/python tests/test_render_screen_lang.py"""
import json, sys, tempfile, types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt005" / "codiesp"))
import codiesp_io as io                 # noqa: E402

CODES = [f"A{i:02d}.{j}" for i in range(10) for j in range(3)]


def _rs():
    sys.modules.setdefault("mistill", types.ModuleType("mistill")); sys.modules["mistill.tasks"] = types.ModuleType("mistill.tasks")
    sys.modules["mistill.tasks"].get_task = lambda name: None
    sys.path.insert(0, str(ROOT / "scripts" / "dt005")); import render_screen as RS   # noqa: E402
    return RS


def _raw(tmp, ids, gold, english=True):
    d = Path(tmp) / "raw" / io.REL / "dev"; (d / "text_files").mkdir(parents=True)
    (d / "devD.tsv").write_text("".join(f"{i}\t{c.lower()}\n" for i in ids for c in gold[i]), encoding="utf-8")
    for i in ids:
        (d / "text_files" / f"{i}.txt").write_text(f"texto sintetico {i}", encoding="utf-8")
    if english:
        (d / "text_files_en").mkdir()
        for i in ids:
            (d / "text_files_en" / f"{i}.txt").write_text(f"synthetic text {i}", encoding="utf-8")
    return Path(tmp) / "raw"


def _args(tmp, raw, ids, **kw):
    inv = Path(tmp) / "inventory.json"; inv.write_text(json.dumps([[c, f"desc {c}"] for c in CODES]))
    pool = Path(tmp) / "pool.txt"; pool.write_text("".join(i + "\n" for i in ids))
    rk = Path(tmp) / "rank.jsonl"; rk.write_text("".join(json.dumps({"doc_id": i, "ranked": [[c, 0.9 - k / 100] for k, c in enumerate(CODES)], "fold": 1}) + "\n" for i in ids))
    return SimpleNamespace(raw=str(raw), source_split="dev", pool_list=str(pool), ranking=str(rk), inventory=str(inv), k=10, complete_top=2, offset=0, n=len(ids), seed=0, **kw)


def test_lang_en_same_shortlists():
    RS = _rs()
    with tempfile.TemporaryDirectory() as tmp:
        ids = [f"S{i:04d}" for i in range(6)]; gold = {i: [CODES[k], CODES[k + 1]] for k, i in enumerate(ids)}
        raw = _raw(tmp, ids, gold)
        es = list(RS.codiesp_rows(_args(tmp, raw, ids)))                      # no --lang attribute at all: the default es
        en = list(RS.codiesp_rows(_args(tmp, raw, ids, lang="en")))
        es2 = list(RS.codiesp_rows(_args(tmp, raw, ids, lang="es")))
        assert [r[0] for r in es] == [r[0] for r in en] == [r[0] for r in es2]
        for (ex, m, text, cands, g), (ex_e, m_e, text_e, cands_e, g_e) in zip(es, en):
            assert m["language"] == "es" and m_e["language"] == "en" and m["source_id"] == m_e["source_id"]
            assert text == f"texto sintetico {m['source_id']}" and text_e == f"synthetic text {m['source_id']}"
            assert cands == cands_e and g == g_e                                   # the shortlist comes from --ranking: identical candidates and order
            assert [c["surface"] for c in cands] == [c["surface"] for c in cands_e] and g["codes"] == sorted(gold[m["source_id"]])
        assert [r[2] for r in es] == [r[2] for r in es2] and [r[3] for r in es] == [r[3] for r in es2]


def test_lang_en_missing_tree_fails():
    RS = _rs()
    with tempfile.TemporaryDirectory() as tmp:
        ids = [f"S{i:04d}" for i in range(3)]; gold = {i: [CODES[0]] for i in ids}
        raw = _raw(tmp, ids, gold, english=False)
        assert len(list(RS.codiesp_rows(_args(tmp, raw, ids, lang="es")))) == 3
        try:
            list(RS.codiesp_rows(_args(tmp, raw, ids, lang="en"))); assert False
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    test_lang_en_same_shortlists(); test_lang_en_missing_tree_fails(); print("RENDER_LANG_TESTS_OK 2")
