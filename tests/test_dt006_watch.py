"""The DT-006 watcher (scripts/dt006/watch/dt006_watch.py) on a synthetic AICR: fake squeue / sacct outputs, logs and artifacts; a baseline
poll, then a poll with transitions. Checks that every failure class becomes the right event: OOM (signature), COMPLETED with missing
outputs, a dependency that never clears, a non-finite loss, a rising term, the memory warning, READY once, acknowledged cancels quiet."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WATCH = ROOT / "scripts/dt006/watch/dt006_watch.py"
RUN_MECH, RUN_RH = "Qwen3-4B__mech_ce_l0.1__s0", "Qwen3-4B__mech_ce_randheads_pool0_l0.1__s0"


def sacct_line(jid, name, state, elapsed="00:10:00", part="rtx-batch", node="a0001", out="", err="", wd=""):
    return "|".join([jid, name, state, elapsed, "0:0", part, node, out, err, wd])


def run_poll(tmp, sq, sa):
    fake = Path(tmp) / "fake"; fake.mkdir(exist_ok=True)
    (fake / "squeue.txt").write_text("\n".join(sq) + "\n"); (fake / "sacct.txt").write_text("\n".join(sa) + "\n")
    env = dict(os.environ, DT006_WATCH_FAKE=str(fake), USER="tester")
    subprocess.run([sys.executable, str(WATCH), "--dir", str(Path(tmp) / "w"), "--once"], check=True, env=env, capture_output=True)
    return (Path(tmp) / "w" / "events.log").read_text().splitlines()


def setup(tmp):
    T = Path(tmp); D = T / "durable"; A = D / "artifacts"; L = T / "logs"; L.mkdir(); W = T / "w"; W.mkdir()
    cfg = json.loads((ROOT / "scripts/dt006/watch/config.json").read_text())
    cfg.update(durable=str(D), logs=str(L), min_jobid=100)
    cfg["cells"]["runs"] = [RUN_MECH, RUN_RH]
    cfg["reads"] = {"6c_bcb": {"desc": "test read", "root": "DT-006/xtask/bigcodebench", "arms": ["armA", "armB"], "files": ["CAUSAL-assess_P2C.json"]}}
    (W / "config.json").write_text(json.dumps(cfg))
    for tag, n in (("conf", 3),):
        (D / "data/codiesp/screen" / tag).mkdir(parents=True); (D / "data/codiesp/screen" / tag / "manifest.jsonl").write_text("{}\n" * n)
    return D, A, L, W


def test_watcher_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        D, A, L, W = setup(tmp)
        R = A / "DT-006/codiesp/pilot/runs"
        for run in (RUN_MECH, RUN_RH):
            (R / run).mkdir(parents=True)
        # baseline: an old failure (INFO only), a pending cell, a running transfer job
        sq0 = ["201_1|cpt_" + RUN_RH + "|RUNNING|00:05:00|b0031|b200-devel|b0031", "300|dt006mcA|PENDING|0:00|(Priority)|rtx-devel|",
               "301|dt006genEnA|PENDING|0:00|(Priority)|rtx-batch|", "302|cpe_" + RUN_MECH + "|PENDING|0:00|(Dependency)|rtx-batch|",
               "303|dt006enA|PENDING|0:00|(Dependency)|rtx-batch|", "999|s1_Qwen3-8B__mech|RUNNING|1:00:00|b0030|b200-devel|b0030"]
        sa0 = [sacct_line("150", "cpt_" + RUN_MECH, "FAILED"), sacct_line("201_1", "cpt_" + RUN_RH, "RUNNING", part="b200-devel"),
               sacct_line("300", "dt006mcA", "PENDING"), sacct_line("301", "dt006genEnA", "PENDING"), sacct_line("302", "cpe_" + RUN_MECH, "PENDING"),
               sacct_line("303", "dt006enA", "PENDING"), sacct_line("999", "s1_Qwen3-8B__mech", "RUNNING", part="b200-devel")]
        ev = run_poll(tmp, sq0, sa0)
        assert any(" STATUS watcher started" in e for e in ev), ev
        assert any(" INFO baseline: cpt_" + RUN_MECH in e for e in ev) and not any(" ALERT " in e for e in ev), ev
        assert not any("s1_Qwen3-8B" in e and " ALERT " in e for e in ev)                       # the 8B session's job is not watched
        # transitions: the RH cell OOMs; dt006mcA completes with good outputs; dt006genEnA completes with a short gen; the eval completes
        # without its records; dt006enA's dependency never clears; metrics: the RH cell NaN + memory near the device; the mech cell rising
        (L / f"cpt_{RUN_RH}.201.err").write_text("Traceback (most recent call last):\n  File x\ntorch.OutOfMemoryError: CUDA out of memory. Tried 230 MiB\n")
        (L / "dt006mcA.300.out").write_text("[t] codiesp transfer steps=mechconf arms=armX armY on a0018 GPU commit abc\n"
                                            "[t] armX mechconf: causal_conf=yes\n[t] armY mechconf: causal_conf=yes\n[t] DT006_TRANSFER_DONE\n")
        (L / "dt006genEnA.301.out").write_text("[t] codiesp transfer steps=gen arms=armX on a0018 GPU commit abc\n"
                                               "[t] armX pack conf rc=0 gens=2 records=2\n")
        with open(R / RUN_RH / "metrics.jsonl", "w") as f:
            for s in range(5, 30, 5):
                f.write(json.dumps({"step": s, "loss": 1.0, "ce": 0.5, "P2": 1.0, "peak_gib": 40 + 5.4 * s}) + "\n")
            f.write('{"step": 30, "loss": NaN, "ce": 0.5, "P2": 1.0, "peak_gib": 160.0}\n')
        with open(R / RUN_MECH / "metrics.jsonl", "w") as f:
            for i, s in enumerate(range(5, 65, 5)):
                f.write(json.dumps({"step": s, "loss": 1.0, "ce": 0.4 + 0.05 * i, "P2": 0.3, "peak_gib": 30}) + "\n")
        X = A / "DT-006/xtask/bigcodebench"
        for arm in ("armA", "armB"):
            (X / arm).mkdir(parents=True); (X / arm / "CAUSAL-assess_P2C.json").write_text("{}")
        (W / "ack").write_text("404   # cancelled by the session\n")
        sq1 = ["303|dt006enA|PENDING|0:00|(DependencyNeverSatisfied)|rtx-batch|", "201_2|cpt_" + RUN_RH + "|RUNNING|00:01:00|b0031|b200-devel|b0031"]
        sa1 = [sacct_line("150", "cpt_" + RUN_MECH, "FAILED"), sacct_line("201_1", "cpt_" + RUN_RH, "FAILED", part="b200-devel"),
               sacct_line("201_2", "cpt_" + RUN_RH, "RUNNING", part="b200-devel"), sacct_line("300", "dt006mcA", "COMPLETED"),
               sacct_line("301", "dt006genEnA", "COMPLETED"), sacct_line("302", "cpe_" + RUN_MECH, "COMPLETED"),
               sacct_line("303", "dt006enA", "PENDING"), sacct_line("404", "dt006bcb", "CANCELLED by 1")]
        ev = run_poll(tmp, sq1, sa1)
        txt = "\n".join(ev)
        assert "ALERT cpt_" + RUN_RH + " [201_1] FAILED" in txt and "OutOfMemoryError" in txt, txt
        assert "DONE dt006mcA [300] COMPLETED" in txt and "2 arms ok" in txt, txt
        assert "ALERT dt006genEnA [301] COMPLETED" in txt and "records 2/3" in txt, txt
        assert "ALERT cpe_" + RUN_MECH + " [302] COMPLETED" in txt and "conf records 0/100" in txt, txt
        assert "pending on 'DependencyNeverSatisfied'" in txt, txt
        assert RUN_RH + ": 1 non-finite" in txt and "WARN " + RUN_RH + ": peak 160 GiB" in txt, txt
        assert RUN_MECH + ": ce rising" in txt, txt
        assert "READY 6c_bcb" in txt, txt
        assert "INFO dt006bcb [404] CANCELLED by 1" in txt and "acknowledged" in txt, txt
        n_alert = txt.count(" ALERT ")
        ev2 = run_poll(tmp, sq1, sa1)                                   # same state again: nothing new (each event once)
        assert len(ev2) == len(ev) and "\n".join(ev2).count(" ALERT ") == n_alert, ev2[len(ev):]
        st = (W / "status.txt").read_text()
        assert "cells:" in st and "reads:" in st and "6c_bcb: READY 2/2" in st, st


def test_watcher_lost_jobs():
    """Jobs pending on a dependency are never eligible, so `sacct -S` never lists them: cancelled there (by the session, or by Slurm for a
    failed afterok parent) they vanish from both queries. The watcher must look them up by id, report the terminal state, ALERT on a job
    no query knows after two polls, and treat a pending array record that became its element as found."""
    with tempfile.TemporaryDirectory() as tmp:
        D, A, L, W = setup(tmp)
        fake = Path(tmp) / "fake"; fake.mkdir(exist_ok=True)
        sq0 = ["305|dt006smolA|PENDING|0:00|(Dependency)|rtx-batch|", "306|dt006smolB|PENDING|0:00|(Dependency)|rtx-batch|",
               "307_[2]|cpt_" + RUN_RH + "|PENDING|0:00|(Dependency)|b200-devel|", "308|dt006smolE|PENDING|0:00|(Dependency)|rtx-batch|"]
        run_poll(tmp, sq0, [])                                                          # baseline: four pending, none in sacct -S
        (W / "ack").write_text("308   # cancelled by the session\n")
        sq1 = ["307_2|cpt_" + RUN_RH + "|RUNNING|00:01:00|b0031|b200-devel|b0031"]
        sa1 = [sacct_line("307_2", "cpt_" + RUN_RH, "RUNNING", part="b200-devel")]
        (fake / "sacct_j.txt").write_text(sacct_line("305", "dt006smolA", "CANCELLED by 20923", "00:00:00") + "\n")   # by-id lookup
        ev = run_poll(tmp, sq1, sa1); txt = "\n".join(ev)
        assert "ALERT dt006smolA [305] CANCELLED by 20923" in txt, txt                  # found by id: the real terminal state
        assert "[306]" not in txt and "[308]" not in txt, txt                           # first absence: no event yet
        assert "307_[2]" not in txt and "START cpt_" + RUN_RH + " [307_2]" in txt, txt  # the array record split, not lost
        ev2 = run_poll(tmp, sq1, sa1); new = "\n".join(ev2[len(ev):])
        assert "ALERT dt006smolB [306] last seen PENDING, now absent from squeue and sacct" in new, new
        assert "INFO dt006smolE [308] last seen PENDING" in new and "acknowledged" in new, new
        assert "305" not in new and "307" not in new, new                               # each event once
        ev3 = run_poll(tmp, sq1, sa1)
        assert len(ev3) == len(ev2), ev3[len(ev2):]                                     # GONE jobs stay quiet
        (fake / "sacct_j.txt").unlink()                                                 # a failing lookup changes nothing
        sq2 = sq1 + ["309|dt006smolD|PENDING|0:00|(Dependency)|rtx-batch|"]
        ev4 = run_poll(tmp, sq2, sa1); ev5 = run_poll(tmp, sq1, sa1); ev6 = run_poll(tmp, sq1, sa1)
        assert not any("[309]" in e for e in ev6[len(ev4):]), ev6[len(ev4):]


def test_watcher_xtask_expected_attr():
    """MuSiQue mq_rank has 12 questions whose teacher trace carries no event (DT-004's own HD-S attributes 90 / 102): a COMPLETED xtask job
    at attr=90/102 is DONE under the expected count; a real shortfall (85 / 102) still ALERTs."""
    with tempfile.TemporaryDirectory() as tmp:
        D, A, L, W = setup(tmp)
        X = A / "DT-006/xtask/musique"
        for arm in ("armA", "armB"):
            (X / arm).mkdir(parents=True)
            for k in ("P2", "P2C"):
                (X / arm / f"CAUSAL-assess_{k}.json").write_text("{}")
        hdr = "[t] xtask musique steps=rank assess arms=armA armB on a0008 GPU commit abc\n"
        (L / "dt006mq.501.out").write_text(hdr + "[t] armA musique: attr=90/102 sets=yes pass2=102 causal=yes\n"
                                           "[t] armB musique: attr=90/102 sets=yes pass2=102 causal=yes\n[t] DT006_XTASK_DONE task=musique\n")
        (L / "dt006mq.502.out").write_text(hdr + "[t] armA musique: attr=85/102 sets=yes pass2=102 causal=yes\n"
                                           "[t] armB musique: attr=90/102 sets=yes pass2=102 causal=yes\n[t] DT006_XTASK_DONE task=musique\n")
        sq0 = ["501|dt006mq|RUNNING|00:10:00|a0008|rtx-batch|a0008", "502|dt006mq|RUNNING|00:10:00|a0012|rtx-batch|a0012"]
        run_poll(tmp, sq0, [sacct_line("501", "dt006mq", "RUNNING"), sacct_line("502", "dt006mq", "RUNNING")])
        ev = run_poll(tmp, [], [sacct_line("501", "dt006mq", "COMPLETED"), sacct_line("502", "dt006mq", "COMPLETED")]); txt = "\n".join(ev)
        assert "DONE dt006mq [501] COMPLETED" in txt and "musique: 2 arms ok" in txt, txt
        assert "ALERT dt006mq [502] COMPLETED" in txt and "attr=85/102" in txt, txt


if __name__ == "__main__":
    test_watcher_end_to_end(); test_watcher_lost_jobs(); test_watcher_xtask_expected_attr(); print("WATCH_TEST_OK")
