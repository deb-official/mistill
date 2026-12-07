"""ef_claims: exclusive claims, stale takeover, done-skip, merged selection writes. Standard library only.
Run: python tests/test_ef_claims.py"""
import json, os, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rebuttal"))
import ef_claims as C   # noqa: E402


def _race(args):
    path, i = args
    return C.try_claim(path, owner=f"w{i}")


def test_exclusive_and_release():
    with tempfile.TemporaryDirectory() as d:
        p = C.claim_path(d, "top40/target", "original", "case_1")
        assert p.name == "top40__target__original__case_1.claim"
        with Pool(8) as pool:
            got = pool.map(_race, [(str(p), i) for i in range(16)])
        assert sum(got) == 1, got                                       # exactly one of 16 concurrent claimers wins
        assert not C.try_claim(p, "late")
        C.release(p); C.release(p)                                      # idempotent
        assert C.try_claim(p, "next")


def test_stale_takeover():
    with tempfile.TemporaryDirectory() as d:
        p = C.claim_path(d, "clean", "flipped", "c")
        assert C.try_claim(p, "dead")
        assert not C.try_claim(p, "w", stale_s=60)
        old = time.time() - 3600; os.utime(p, (old, old))
        assert C.try_claim(p, "w2", stale_s=60)                        # stale: taken over
        assert json.loads(p.read_text())["owner"] == "w2"
        assert any(x.name.startswith(p.name + ".stale.") for x in p.parent.iterdir())
        assert not C.try_claim(p, "w3", stale_s=60)                    # the fresh claim holds
        assert C.touch_claim(p) and not C.touch_claim(p.with_name("missing.claim"))


def test_slot_done():
    with tempfile.TemporaryDirectory() as d:
        assert not C.slot_done(d, "clean", "original", "x", 4)
        g = Path(d) / "clean" / "original" / "generations"; g.mkdir(parents=True)
        for k in range(3):
            (g / f"x__s{k}.txt").write_text("a")
        assert not C.slot_done(d, "clean", "original", "x", 4)
        (g / "x__s3.txt").write_text("a")
        assert C.slot_done(d, "clean", "original", "x", 4)


def _writer(args):
    path, i = args
    sel = {"model": "m", "sets": {"s": 1}, "cases": {f"c{i}": {"original": {"n": i}}}}
    C.merge_json(path, C.merge_cases(sel))
    return i


def test_merge_json_keeps_every_writer():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "selection.json"
        p.write_text(json.dumps({"model": "m", "sets": {"s": 1}, "cases": {"old": {"flipped": {"n": -1}}}}))
        with Pool(8) as pool:
            pool.map(_writer, [(str(p), i) for i in range(24)])
        got = json.loads(p.read_text())
        assert set(got["cases"]) == {"old"} | {f"c{i}" for i in range(24)}, sorted(got["cases"])
        assert got["sets"] == {"s": 1}
        sel = {"model": "m", "sets": {"s": 1}, "cases": {"old": {"original": {"n": 5}}}}
        C.merge_json(p, C.merge_cases(sel))
        assert json.loads(p.read_text())["cases"]["old"] == {"flipped": {"n": -1}, "original": {"n": 5}}


def test_watch_decide():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dt004"))
    from b1_watch import decide
    t = "shardjob:7"
    assert decide(True, t, t) == "wait"                                # the job finished its own slot; log line not visible yet: keep the claim
    assert decide(True, "", t) == "cancel"                             # a worker finished it and released
    assert decide(True, "h:1:9", t) == "cancel"                        # a worker finished it, release pending
    assert decide(False, "h:1:9", t) == "cancel"                       # a worker is generating it
    assert decide(False, "", t) == "claim"
    assert decide(False, t, t) == "touch"
    assert decide(False, "shardjob:3", t) == "wait"                    # an ended job's claim: the orphan sweep releases it


def _appender(args):
    path, i = args
    for k in range(50):
        C.append_lines(path, [json.dumps({"w": i, "k": k}) + "\n"])
    return i


def test_append_lines_keeps_every_line():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gen_meta.jsonl"
        with Pool(8) as pool:
            pool.map(_appender, [(str(p), i) for i in range(8)])
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        assert len(rows) == 400 and len({(r["w"], r["k"]) for r in rows}) == 400


def test_watch_orphaned():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dt004"))
    from b1_watch import orphaned
    live = {"100", "200"}
    assert orphaned("shardjob:300", live) and not orphaned("shardjob:100", live)
    assert orphaned("a0019:3515895:1486236", live)                    # the devel worker that hit its wall limit
    assert not orphaned("a0012:2542291:200", live)                     # a live claim worker
    assert not orphaned("mac:123:-", live)                             # not a Slurm job: never released by the watcher


def test_done_marker_never_taken_over():
    with tempfile.TemporaryDirectory() as d:
        p = C.claim_path(d, "clean", "original", "c")
        assert C.try_claim(p, "w1")
        C.mark_done(p, "w1")
        assert not C.try_claim(p, "w2")                                 # held as done
        old = time.time() - 7200; os.utime(p, (old, old))
        assert not C.try_claim(p, "w3", stale_s=60)                     # never taken over, however old
        assert json.loads(p.read_text())["done"] is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
