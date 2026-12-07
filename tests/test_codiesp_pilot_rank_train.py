"""The DT-006 CodiEsp pilot's held-out candidate lists (scripts/dt006/codiesp_pilot_rank_train.py) with an injected fit / rank pair
(no sklearn on this device): fold 0 = the ret_val rows verbatim; no document is ranked by a fit that contains it; every train document
ranked once; the descriptive macro recall. And the train-batch render path of render_screen.codiesp_rows on a synthetic raw tree
(gold from train/trainD.tsv, text from train/text_files -- nothing read from dev). Synthetic ids and codes only."""
import json, sys, tempfile, types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt006")); sys.path.insert(0, str(ROOT / "scripts" / "dt005" / "codiesp"))
import codiesp_pilot_rank_train as RT   # noqa: E402
import codiesp_io as io                 # noqa: E402

CODES = [f"A{i:02d}.{j}" for i in range(10) for j in range(3)]           # 30 inventory codes


def _order(n=500):
    return [f"S{i:04d}" for i in range(n)]


def test_fold_blocks_and_heldout_rows():
    order = _order(); blocks = RT.fold_blocks(order)
    assert len(blocks) == 5 and all(len(b) == 100 for b in blocks) and blocks[0] == order[:100] and blocks[4] == order[400:]
    ret_val = {d: [[c, 1.0 - k / 100] for k, c in enumerate(CODES)] for d in blocks[0]}
    fits = []

    def fit_fn(fit_ids):
        fits.append(set(fit_ids)); return frozenset(fit_ids)

    def rank_fn(model, qids):
        assert not (model & set(qids)), "a query document inside its own fit"
        return [[[c, 0.5] for c in CODES] for _ in qids]

    rows = RT.rank_heldout(blocks, ret_val, fit_fn, rank_fn)
    assert len(rows) == 500 and [r["doc_id"] for r in rows] == order
    assert all(r["fold"] == 0 and r["ranked"] is ret_val[r["doc_id"]] for r in rows[:100])            # verbatim: the same objects
    assert [r["ranked"] for r in rows[:100]] == [ret_val[d] for d in blocks[0]]
    assert len(fits) == 4 and all(len(f) == 400 for f in fits)
    for f, block in zip(fits, blocks[1:]):
        assert not (f & set(block)) and f == set(order) - set(block)
    assert [r["fold"] for r in rows[100:]] == [f for f in range(1, 5) for _ in range(100)]
    # fold 0 must be exactly ret_val
    try:
        RT.rank_heldout(blocks, {d: ret_val[d] for d in blocks[0][:99]}, fit_fn, rank_fn); assert False
    except AssertionError as e:
        assert "ret_val" in str(e)
    # the recall reader: gold in the top-K of each row
    gold = {d: {CODES[0], CODES[29]} for d in order}
    m = RT.macro_recall(rows, gold)
    assert m["pooled"]["n_docs"] == 500 and m["fold0"]["macro_recall@100"] == 1.0 and m["fold3"]["macro_recall@500"] == 1.0
    gold2 = {d: {CODES[29], "ZZZ.9"} for d in order}                                                   # one gold code outside every list
    assert RT.macro_recall(rows, gold2)["fold1"]["macro_recall@300"] == 0.5


def _raw(tmp, ids, gold):
    d = Path(tmp) / "raw" / io.REL / "train"; (d / "text_files").mkdir(parents=True)
    (d / "trainD.tsv").write_text("".join(f"{i}\t{c.lower()}\n" for i in ids for c in gold[i]), encoding="utf-8")
    for i in ids:
        (d / "text_files" / f"{i}.txt").write_text(f"texto sintetico {i}", encoding="utf-8")
    return Path(tmp) / "raw"


def test_render_train_rows():
    """render_screen.codiesp_rows with --source-split train reads train gold and train text (no dev tree exists in the fixture)."""
    sys.modules.setdefault("mistill", types.ModuleType("mistill")); sys.modules["mistill.tasks"] = types.ModuleType("mistill.tasks")
    sys.modules["mistill.tasks"].get_task = lambda name: None                 # render_screen imports get_task at module level (torch); only codiesp_rows is exercised
    sys.path.insert(0, str(ROOT / "scripts" / "dt005")); import render_screen as RS   # noqa: E402
    with tempfile.TemporaryDirectory() as tmp:
        ids = [f"S{i:04d}" for i in range(6)]; gold = {i: [CODES[k], CODES[k + 1]] for k, i in enumerate(ids)}
        raw = _raw(tmp, ids, gold)
        inv = Path(tmp) / "inventory.json"; inv.write_text(json.dumps([[c, f"desc {c}"] for c in CODES]))
        pool = Path(tmp) / "pool.txt"; pool.write_text("".join(i + "\n" for i in ids))
        rk = Path(tmp) / "rank.jsonl"; rk.write_text("".join(json.dumps({"doc_id": i, "ranked": [[c, 0.9 - k / 100] for k, c in enumerate(CODES)], "fold": 1}) + "\n" for i in ids))
        args = SimpleNamespace(raw=str(raw), source_split="train", pool_list=str(pool), ranking=str(rk), inventory=str(inv), k=10, complete_top=2, offset=0, n=6, seed=0)
        rows = list(RS.codiesp_rows(args))
        assert [m["source_id"] for _, m, _, _, _ in rows] == ids and all(ex.startswith("ce") for ex, *_ in rows)
        for ex, meta, text, cands, g in rows:
            assert text == f"texto sintetico {meta['source_id']}" and g["codes"] == sorted(gold[meta["source_id"]]) and g["titles"] == g["codes"]
            surf = [c["surface"] for c in cands]
            assert len(set(surf)) == len(surf) and sum(not c["completed"] for c in cands) == 10 and all(c["desc"].startswith("desc") for c in cands)
        args.source_split = "dev"
        try:
            list(RS.codiesp_rows(args)); assert False
        except FileNotFoundError:
            pass                                                                 # the fixture has no dev tree: train really was read


if __name__ == "__main__":
    test_fold_blocks_and_heldout_rows(); test_render_train_rows(); print("ok")
