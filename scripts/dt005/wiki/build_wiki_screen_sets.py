"""DT-005 screen, Stage A (Wikipedia, LF-WikiSeeAlso-320K): the development carve, the leakage audit and an inductive
label representation, from the raw release (DS-002). CPU-only, streaming, deterministic (seed 20261027). Public data.

Why this carve: every query inspected before this screen came from the TEST split (the five TR-002/003 pilot articles and the
2,000 RT-001/002 bake-off queries), and the release has no validation split. The first build (2026-10-27, --carve-split trn)
showed that train and test were not built alike -- 94,951 train instances (13.7%) list their own article as a See-also target
and test has none; 2.11 vs 3.05 labels per instance -- so a train-derived development set would not resemble a confirmation
set. The declared carve is therefore from TEST, minus the 2,005 inspected ids and minus test articles whose content
duplicates a train article; the rest of test stays reserved. Previously inspected ids are listed with their split, so the
exclusion is checkable rather than asserted.

Label text: `lbl.json` carries titles only. The historical `hybrid` representation recovered a 240-char lead for a label from
its own article wherever that article was a train OR test instance -- transductive access to test-split text. The declared
alternatives here are `title` (no feature access) and `trnlead` (title + the lead of the label's article only when that
article is a TRAIN instance). No gold link of any held-out instance is used to build any feature.

Outputs under --out (data/wikiseealso/screen_v1/): order.json (the seeded order of train instances), ret_val.txt / screen_pool.txt
(1,000 uids each, disjoint), queries_{ret_val,screen_pool}.jsonl.gz (uid, title, full demojibaked content, gold indices + titles),
labels_trnlead.jsonl.gz, leakage.json, previously_inspected.json, meta.json, BUILD.txt, SHA256SUMS (written by the caller).
"""
import argparse, gzip, hashlib, json, random, re, sys, time
from collections import Counter
from pathlib import Path

SEED = 20261027
LEAD_CHARS = 240
N_RET_VAL, N_POOL = 1000, 1000


def demojibake(s):
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def as_list(v):
    return v if isinstance(v, list) else json.loads(v)


def stream(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="the LF-WikiSeeAlso-320K directory (trn.json, tst.json, lbl.json)")
    ap.add_argument("--pilot-manifest", default="", help="TR-002 pilot_manifest.jsonl (the five inspected articles)")
    ap.add_argument("--pilotb", default="", help="RT-001/002 queries.jsonl.gz (the 2,000 inspected test queries)")
    ap.add_argument("--carve-split", choices=("tst", "trn"), default="tst",
                    help="where the development carve comes from (default tst: train and test differ -- self-pairs, labels per instance)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = [{"idx": i, "uid": r["uid"], "title": demojibake(r["title"])} for i, r in enumerate(stream(raw / "lbl.json"))]
    lab_of_uid = {l["uid"]: l["idx"] for l in labels}
    log(f"labels {len(labels):,}")

    # pass 1 over both corpora: ids, targets, content hashes; train-only leads for labels
    inst = {}                                   # (split, uid) -> dict(title, targets, md5, n_chars)
    lead_trn = {}
    n_dup_uid = Counter()
    for split, fn in (("trn", "trn.json"), ("tst", "tst.json")):
        for r in stream(raw / fn):
            c = demojibake(r.get("content", ""))
            key = (split, r["uid"])
            if key in inst:
                n_dup_uid[split] += 1
            inst[key] = {"title": demojibake(r["title"]), "targets": as_list(r["target_ind"]),
                         "md5": hashlib.md5(c.encode()).hexdigest(), "n_chars": len(c)}
            if split == "trn" and r["uid"] in lab_of_uid and r["uid"] not in lead_trn and c.strip():
                lead_trn[r["uid"]] = " ".join(c.strip()[:LEAD_CHARS].split())
        log(f"{split}: {sum(1 for k in inst if k[0] == split):,} instances")
    trn = [u for (s, u) in inst if s == "trn"]
    tst = [u for (s, u) in inst if s == "tst"]

    # data card
    def card(split, uids):
        nt = [len(inst[(split, u)]["targets"]) for u in uids]
        ch = sorted(inst[(split, u)]["n_chars"] for u in uids)
        q = lambda p: ch[min(int(p * len(ch)), len(ch) - 1)]
        return {"n": len(uids), "labels_per_instance_mean": round(sum(nt) / len(nt), 3), "zero_label": sum(1 for x in nt if x == 0),
                "content_chars_p50": q(0.5), "content_chars_p90": q(0.9), "content_chars_p99": q(0.99), "empty_content": sum(1 for x in ch if x == 0)}
    meta = {"seed": SEED, "n_labels": len(labels), "trn": card("trn", trn), "tst": card("tst", tst),
            "duplicate_uid_lines": dict(n_dup_uid),
            "labels_observed_trn": len({t for u in trn for t in inst[("trn", u)]["targets"]}),
            "labels_observed_tst": len({t for u in tst for t in inst[("tst", u)]["targets"]}),
            "labels_with_trn_lead": len(lead_trn)}

    # leakage audit
    trn_md5 = Counter(inst[("trn", u)]["md5"] for u in trn)
    tst_md5 = {inst[("tst", u)]["md5"] for u in tst}
    empty = hashlib.md5(b"").hexdigest()
    title_trn = {inst[("trn", u)]["title"] for u in trn}
    leak = {"uid_in_both_splits": len(set(trn) & set(tst)),
            "title_in_both_splits": len(title_trn & {inst[("tst", u)]["title"] for u in tst}),
            "content_md5_shared_trn_tst": len((set(trn_md5) - {empty}) & tst_md5),
            "content_md5_duplicated_within_trn": sum(1 for h, n in trn_md5.items() if n > 1 and h != empty),
            "self_pairs_trn": sum(1 for u in trn if lab_of_uid.get(u) in set(inst[("trn", u)]["targets"])),
            "self_pairs_tst": sum(1 for u in tst if lab_of_uid.get(u) in set(inst[("tst", u)]["targets"]))}

    # previously inspected (all test-split, by construction of TR-002/003 and RT-001/002)
    prev = {"pilot": [], "pilotB": []}
    if args.pilot_manifest and Path(args.pilot_manifest).exists():
        uid_of_title = {}
        for (s, u), v in inst.items():
            uid_of_title.setdefault(v["title"], u)
        for l in Path(args.pilot_manifest).read_text().splitlines():
            if l.strip():                              # the TR-002 manifest names the article by title
                m = json.loads(l); t = m.get("article") or m.get("title")
                prev["pilot"].append(uid_of_title.get(t, t.replace(" ", "_")))
    if args.pilotb and Path(args.pilotb).exists():
        with gzip.open(args.pilotb, "rt", encoding="utf-8") as fh:
            prev["pilotB"] = [json.loads(l)["uid"] for l in fh]
    prev_split = {k: Counter("trn" if ("trn", u) in inst else "tst" if ("tst", u) in inst else "absent" for u in v) for k, v in prev.items()}
    excluded = set(prev["pilot"]) | set(prev["pilotB"])

    # the carve: seeded order of --carve-split instances with >= 1 target and non-empty content, minus anything inspected and,
    # for a test carve, minus articles whose content duplicates a train article (a supervised model could have seen them)
    rng = random.Random(SEED)
    cs = args.carve_split
    pool_from = tst if cs == "tst" else trn
    dup = (set(trn_md5) - {empty}) if cs == "tst" else set()
    elig = sorted(u for u in pool_from if inst[(cs, u)]["targets"] and inst[(cs, u)]["n_chars"] > 0 and u not in excluded
                  and inst[(cs, u)]["md5"] not in dup)
    rng.shuffle(elig)
    order = elig[: N_RET_VAL + N_POOL + 2000]
    ret_val, pool = order[:N_RET_VAL], order[N_RET_VAL:N_RET_VAL + N_POOL]
    (out / "order.json").write_text(json.dumps({"seed": SEED, "split": cs, "rule": f"{cs} instances with >=1 target and non-empty content, minus the inspected ids"
                                                + (" and train-duplicate contents" if cs == "tst" else "") + ", sorted then shuffled", "order": order}))
    (out / "ret_val.txt").write_text("\n".join(ret_val) + "\n")
    (out / "screen_pool.txt").write_text("\n".join(pool) + "\n")

    # reciprocal see-also inside the carve (a graph-leakage diagnostic for any supervised model; the zero-shot encoder sees none)
    title_of = {l["idx"]: l["title"] for l in labels}
    def recip(u):
        n = 0
        a = lab_of_uid.get(u)
        for t in inst[(cs, u)]["targets"]:
            b_uid = labels[t]["uid"]
            for s in ("trn", "tst"):
                if (s, b_uid) in inst and a is not None and a in set(inst[(s, b_uid)]["targets"]):
                    n += 1; break
        return n
    leak["reciprocal_targets_in_pool"] = sum(recip(u) for u in pool)
    leak["pool_targets"] = sum(len(inst[(cs, u)]["targets"]) for u in pool)
    leak["pool_self_pairs"] = sum(1 for u in pool if lab_of_uid.get(u) in set(inst[(cs, u)]["targets"]))

    # pass 2: the content of the carve only
    want = set(ret_val) | set(pool)
    rows = {}
    for r in stream(raw / ("tst.json" if cs == "tst" else "trn.json")):
        if r["uid"] in want:
            c = demojibake(r.get("content", ""))
            g = inst[(cs, r["uid"])]["targets"]
            rows[r["uid"]] = {"uid": r["uid"], "title": demojibake(r["title"]), "content": c, "gold_ind": g,
                              "gold_titles": [title_of[t] for t in g]}
    for name, ids in (("ret_val", ret_val), ("screen_pool", pool)):
        with gzip.open(out / f"queries_{name}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for u in ids:
                fh.write(json.dumps(rows[u], ensure_ascii=False) + "\n")
    # body-mention proxy: a gold title found verbatim (case-folded, word-bounded) in the article text
    def mentioned(r):
        low = r["content"].lower()
        return sum(1 for t in r["gold_titles"] if re.search(r"(?<!\w)" + re.escape(t.lower()) + r"(?!\w)", low))
    meta["pool_gold_titles_in_body"] = {"mentioned": sum(mentioned(rows[u]) for u in pool), "total": leak["pool_targets"]}
    with gzip.open(out / "labels_trnlead.jsonl.gz", "wt", encoding="utf-8") as fh:
        for l in labels:
            fh.write(json.dumps({"idx": l["idx"], "uid": l["uid"], "title": l["title"], "lead": lead_trn.get(l["uid"], "")}, ensure_ascii=False) + "\n")
    meta.update({"carve_split": cs, "eligible": len(elig), "excluded_inspected": len(excluded), "excluded_train_duplicates": sum(1 for u in pool_from if inst[(cs, u)]["md5"] in dup), "n_ret_val": len(ret_val), "n_screen_pool": len(pool), "lead_chars": LEAD_CHARS})
    (out / "leakage.json").write_text(json.dumps(leak, indent=2))
    (out / "previously_inspected.json").write_text(json.dumps({"ids": prev, "split_of": {k: dict(v) for k, v in prev_split.items()},
                                                               "overlap_with_carve": len(excluded & set(order))}, indent=2))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "BUILD.txt").write_text(f"built {time.strftime('%Y-%m-%dT%H:%M:%S')} by {Path(__file__).name} seed {SEED}\n")
    print(json.dumps({"meta": meta, "leakage": leak, "previously_inspected_split": {k: dict(v) for k, v in prev_split.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
