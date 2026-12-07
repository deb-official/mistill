#!/usr/bin/env python3
"""DT-004 B2, Stage 1 (PLAN/DT-004-GENERALITY.md E7, §3.2, §5.2): MuSiQue-Ans (CC BY 4.0; StonyBrookNLP/musique v1.0) ->
the frozen split. Public data: questions, passages and answers may be printed and quoted.

  split   verify the official zip by sha256, extract the Ans files, group questions, assign groups to sets, write
          <out>/split_v1/{split_manifest.json, SHA256SUMS, <set>/{examples.jsonl, ids.txt}}.
  render  (Stage 2) <out>/<set>/{manifest.jsonl, <ex>/prompt.txt, <ex>/spans.json, candidates.json} from split_v1/<set>/examples.jsonl
          through the task adapter (src/mistill/tasks/musique.py: build_prompt, passage_candidates); --sets selects; --limit for smokes;
          --order FILE --order-key KEY --name NAME renders the ids listed under KEY of an order file, in that order, into <out>/NAME.
  order   (Stage 3 amendment, 2026-10-23) <out>/split_v1_orders/mq_train_order_v2.json: split_v1's mq_train frozen order puts the
          oversized groups FIRST, so its first 100 questions (the Stage-3 development batch) are one component (t407) and any n_train
          prefix would be one or two components. order_v2 leaves every set's MEMBERSHIP and split_v1's hashes unchanged and writes:
          `dev_v1` (those first 100, development history), `dev_v2` (a development sample of ONE question per group, groups in a
          seeded hash order, the question within a group by seeded hash, dev_v1 excluded) and `order` (a group-PROPORTIONAL interleave
          of the rest -- key (rank-in-group + u_group) / n_group, ranks by seeded hash -- so every prefix is a group-stratified sample
          of mq_train; dev_v1 + dev_v2 appended LAST, so any prefix that leaves them out excludes the development questions).

Grouping (the dependence unit of every bootstrap and the disjointness unit of every set): the connected components
of questions over their COMPOSING SINGLE-HOP IDS (the numbers in `2hop__482757_12019`, = the decomposition's `id`s):
two questions that share a single-hop sub-question share its bridge entity and its supporting paragraph, and a 3- / 4-hop
derivative shares the 2-hop base it extends. Supporting-paragraph titles are NOT part of the grouping (measured
2026-10-23: adding them merges 13,193 of 19,938 training questions into one component through one hub title); the
titles shared between sets are reported as a diagnostic. Train and dev share no composing id (measured: 0), so the
reserved dev slices are disjoint from every training-side set by construction.

Assignment (deterministic; `--seed`): groups sorted by key, shuffled once; train groups larger than --big-group go to
mq_train directly (they cannot fit a 100-question ranking set; declared), then the shuffled order fills mq_rank
(whole groups of at most --rank-max-group questions until >= --rank-min, with at least --rank-min-multi 3- / 4-hop
questions taken first: many small clusters for the ranking and its bootstrap, the hop mix near train's), the mq_val POOL (groups of at most --val-max-group until >= --val-min; the lock sizes the prefix actually
used), and mq_train takes the rest; dev groups fill mq_eval (until >= --eval-min) and mq_pairs takes the rest. Within a
set the frozen order is the shuffled group order, questions by id inside a group; every later sizing is a PREFIX of
that order. The official `dev_test_singlehop_questions_v1.0.json` (seed-dataset single-hop ids that occur in MuSiQue
dev / test) is recorded with its hash and counts; its exclusion applies to training on those seed datasets, which
DT-004 does not do; it removes nothing from the reserved slices (E7).
"""
import argparse, collections, hashlib, json, random, re, time, zipfile
from pathlib import Path

ZIP_SHA256 = "98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd"      # musique_v1.0.zip, 272,049,578 B (downloaded 2026-10-23)
FILES = {"train": "data/musique_ans_v1.0_train.jsonl", "dev": "data/musique_ans_v1.0_dev.jsonl", "test": "data/musique_ans_v1.0_test.jsonl",
         "singlehop": "data/dev_test_singlehop_questions_v1.0.json"}


def sha(p, text=None):
    h = hashlib.sha256()
    if text is not None:
        h.update(text.encode()); return h.hexdigest()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def composing(ex):
    return [int(x) for x in ex["id"].split("__", 1)[1].split("_")]


def hops(ex):
    return int(re.match(r"(\d)hop", ex["id"]).group(1))


def components(exs):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for e in exs:
        c = composing(e)
        for k in c[1:]:
            parent[find(c[0])] = find(k)
    comp = collections.defaultdict(list)
    for e in exs:
        comp[find(composing(e)[0])].append(e)
    groups = {}
    for root, members in comp.items():
        key = min(x for m in members for x in composing(m))
        groups[key] = sorted(members, key=lambda m: m["id"])
    return groups                                             # {min composing id: [examples sorted by id]}


def take(order, want, used, max_group=None, min_multi=0):
    """Whole groups from `order` (skipping used keys and, with max_group, groups larger than it) until >= want
    questions; with min_multi, a first pass over the same order takes only groups holding a 3- or 4-hop question until
    at least min_multi such questions are in (the small groups are 2-hop-heavy); returns the keys taken."""
    out, n, multi = [], 0, 0
    if min_multi:
        for k, members in order:
            if multi >= min_multi or k in used or (max_group and len(members) > max_group):
                continue
            m = sum(hops(e) > 2 for e in members)
            if m:
                out.append(k); used.add(k); n += len(members); multi += m
    for k, members in order:
        if k in used or n >= want or (max_group and len(members) > max_group):
            continue
        out.append(k); used.add(k); n += len(members)
    return out


def _h(*parts):
    return int(hashlib.sha256("|".join(str(x) for x in parts).encode()).hexdigest()[:16], 16)


def order_v2(args):
    src = Path(args.out) / "split_v1" / "mq_train" / "examples.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    by_g = {}
    for r in rows:
        by_g.setdefault(r["group_id"], []).append(r)
    dev1 = [r["id"] for r in rows[: args.dev_v1]]
    used = set(dev1)
    groups = sorted(by_g, key=lambda g: _h(args.seed, "dev2-group", g))
    dev2 = []
    for g in groups:
        if len(dev2) >= args.dev_v2:
            break
        cand = [r for r in by_g[g] if r["id"] not in used]
        if cand:
            dev2.append(min(cand, key=lambda r: _h(args.seed, "dev2-q", r["id"]))["id"])
    used |= set(dev2)
    keyed = []
    for g, members in by_g.items():
        ms = sorted((r for r in members if r["id"] not in used), key=lambda r: _h(args.seed, "rank", r["id"]))
        u = _h(args.seed, "u", g) / 16 ** 16
        n = len(members)
        keyed += [((i + u) / n, _h(args.seed, "tie", r["id"]), r["id"]) for i, r in enumerate(ms)]
    order = [x[2] for x in sorted(keyed)] + dev1 + dev2
    assert len(order) == len(rows) == len(set(order))
    info = {r["id"]: r for r in rows}
    import collections
    prefix = lambda n: len({info[i]["group_id"] for i in order[:n]})
    out = Path(args.out) / "split_v1_orders"; out.mkdir(parents=True, exist_ok=True)
    rec = {"version": "order_v2", "set": "mq_train", "seed": args.seed, "built_from": "split_v1/mq_train/examples.jsonl",
           "built_from_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "dev_v1": dev1, "dev_v2": dev2, "order": order,
           "dev_v2_groups": len({info[i]["group_id"] for i in dev2}), "dev_v2_hops": dict(collections.Counter(info[i]["n_hops"] for i in dev2)),
           "groups_in_prefix": {n: prefix(n) for n in (100, 500, 1000, 2000, 4000)}}
    (out / "mq_train_order_v2.json").write_text(json.dumps(rec, indent=0))
    print(f"order_v2: {len(order)} questions; dev_v2 {len(dev2)} from {rec['dev_v2_groups']} groups, hops {rec['dev_v2_hops']}; "
          f"distinct groups in the first 100 / 500 / 1000 / 2000 / 4000 of the training order: {list(rec['groups_in_prefix'].values())} "
          f"(split_v1's own order: {len({r['group_id'] for r in rows[:100]})} / {len({r['group_id'] for r in rows[:2000]})} in the first 100 / 2000)")
    return 0


def render(args):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from mistill.tasks import musique as mq
    root = Path(args.out); src = root / "split_v1"
    for name in [x for x in args.sets.split(",") if x]:
        rows = [json.loads(l) for l in (src / name / "examples.jsonl").read_text().splitlines() if l.strip()]
        if args.order:
            ids = json.loads(Path(args.order).read_text())[args.order_key]
            by_id = {r["id"]: r for r in rows}
            rows = [by_id[i] for i in ids]
        if args.limit:
            rows = rows[: args.limit]
        d = root / (args.name or name)
        if (d / "manifest.jsonl").exists() and not args.force:
            print(f"{name}: exists ({d}); --force to re-render"); continue
        d.mkdir(parents=True, exist_ok=True)
        manifest, cands = [], {}
        for r in rows:
            prompt, spans, cs = mq.render_example(r)
            ex = r["id"]
            (d / ex).mkdir(exist_ok=True)
            (d / ex / "prompt.txt").write_text(prompt); (d / ex / "spans.json").write_text(json.dumps(spans))
            cands[ex] = cs
            manifest.append({"example_id": ex, "split": "train" if r["origin_split"] == "train" else "test", "set": name, "order": r["order"],
                             "group_id": r["group_id"], "n_hops": r["n_hops"], "composing_ids": r["composing_ids"], "support_idx": r["support_idx"],
                             "gold": {"answer": r["answer"], "aliases": list(r["answer_aliases"])}, "n_passages": len(r["paragraphs"]),
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "prompt_chars": len(prompt),
                             "n_candidates": len(cs), "prompt_version": mq.PROMPT_VERSION})
        (d / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest))
        (d / "candidates.json").write_text(json.dumps({"version": mq.CAND_VERSION, "set": name, "examples": cands}, ensure_ascii=False))
        import statistics
        print(f"{name}: {len(manifest)} rendered -> {d}; prompt chars p50 {statistics.median(m['prompt_chars'] for m in manifest):,.0f}; "
              f"candidates per example p50 {statistics.median(m['n_candidates'] for m in manifest):.0f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("--raw", required=True, help="dir holding musique_v1.0.zip (+ .sha256)")
    sp.add_argument("--out", required=True, help="data/musique root; writes <out>/split_v1/")
    sp.add_argument("--seed", type=int, default=20261023)
    sp.add_argument("--rank-min", type=int, default=100); sp.add_argument("--val-min", type=int, default=1200)
    sp.add_argument("--eval-min", type=int, default=1600); sp.add_argument("--big-group", type=int, default=300)
    sp.add_argument("--rank-max-group", type=int, default=6, help="mq_rank takes groups of at most this many questions (many small clusters for the ranking and its bootstrap)")
    sp.add_argument("--val-max-group", type=int, default=40, help="mq_val takes groups of at most this many questions")
    sp.add_argument("--rank-min-multi", type=int, default=28, help="mq_rank holds at least this many 3- / 4-hop questions (train has 28 %% of them)")
    sp.add_argument("--force", action="store_true")
    rp = sub.add_parser("render")
    rp.add_argument("--out", required=True, help="data/musique root (holds split_v1/)")
    rp.add_argument("--sets", default="mq_train,mq_rank,mq_val,mq_eval,mq_pairs")
    rp.add_argument("--limit", type=int, default=0, help="render only the first N examples of each set (smokes); the rendered set is then a PREFIX of the frozen order")
    rp.add_argument("--force", action="store_true")
    rp.add_argument("--order", default="", help="an order file (the `order` subcommand); render the ids under --order-key in that order")
    rp.add_argument("--order-key", default="order"); rp.add_argument("--name", default="", help="output dir name under --out (default: the set name)")
    op = sub.add_parser("order")
    op.add_argument("--out", required=True, help="data/musique root (holds split_v1/)"); op.add_argument("--seed", type=int, default=20261023)
    op.add_argument("--dev-v1", type=int, default=100, help="the Stage-3 development batch = the first N of split_v1's mq_train order")
    op.add_argument("--dev-v2", type=int, default=150, help="development sample size: one question per group")
    args = ap.parse_args()
    if args.cmd == "render":
        return render(args)
    if args.cmd == "order":
        return order_v2(args)
    raw, out = Path(args.raw), Path(args.out) / "split_v1"
    zp = raw / "musique_v1.0.zip"
    zs = sha(zp); assert zs == ZIP_SHA256, f"{zp}: sha256 {zs} != pinned {ZIP_SHA256}"
    ext = raw / "extract"
    with zipfile.ZipFile(zp) as z:
        for name in FILES.values():
            if not (ext / name).exists():
                z.extract(name, ext)
    src_hash = {k: sha(ext / v) for k, v in FILES.items()}
    load = lambda k: [json.loads(l) for l in (ext / FILES[k]).read_text().splitlines() if l.strip()]
    tr, dv = load("train"), load("dev")
    n_test = sum(1 for l in (ext / FILES["test"]).read_text().splitlines() if l.strip())
    sh = json.loads((ext / FILES["singlehop"]).read_text())
    ctr = {c for e in tr for c in composing(e)}; cdv = {c for e in dv for c in composing(e)}
    overlap_ids = sorted(ctr & cdv)
    gtr, gdv = components(tr), components(dv)
    rng = random.Random(args.seed)
    order_tr = sorted(gtr.items()); rng.shuffle(order_tr)
    order_dv = sorted(gdv.items()); rng.shuffle(order_dv)
    used = set()
    big = [k for k, m in order_tr if len(m) > args.big_group]; used.update(big)
    # training-side exclusion rule (E7): a train question sharing a composing id with dev would leave the training-side sets
    excl_keys = {k for k, m in order_tr if any(c in cdv for e in m for c in composing(e))}; used.update(excl_keys)
    sets = {"mq_rank": take(order_tr, args.rank_min, used, args.rank_max_group, args.rank_min_multi), "mq_val": take(order_tr, args.val_min, used, args.val_max_group)}
    sets["mq_train"] = big + [k for k, _ in order_tr if k not in used]
    used_dv = set()
    sets["mq_eval"] = take(order_dv, args.eval_min, used_dv); sets["mq_pairs"] = [k for k, _ in order_dv if k not in used_dv]
    origin = {"mq_rank": "train", "mq_val": "train", "mq_train": "train", "mq_eval": "dev", "mq_pairs": "dev"}
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; a frozen split is not rebuilt without --force")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "split_v1", "seed": args.seed,
                "params": {"rank_min": args.rank_min, "val_min": args.val_min, "eval_min": args.eval_min, "big_group": args.big_group,
                           "rank_max_group": args.rank_max_group, "val_max_group": args.val_max_group, "rank_min_multi": args.rank_min_multi},
                "source": {"zip": zp.name, "zip_sha256": zs, "zip_bytes": zp.stat().st_size, "files": FILES, "file_sha256": src_hash,
                           "license": "CC BY 4.0 (StonyBrookNLP/musique)", "counts": {"train": len(tr), "dev": len(dv), "test_unlabelled_unused": n_test}},
                "grouping": {"unit": "connected components over composing single-hop ids within a split", "train_groups": len(gtr), "dev_groups": len(gdv),
                             "train_largest": sorted((len(m) for m in gtr.values()), reverse=True)[:5], "dev_largest": sorted((len(m) for m in gdv.values()), reverse=True)[:5],
                             "train_big_groups_to_mq_train": [{"key": k, "n": len(gtr[k])} for k in big]},
                "overlap": {"train_dev_shared_composing_ids": len(overlap_ids), "train_groups_excluded_for_sharing_a_dev_single_hop": sorted(excl_keys),
                            "seed_dataset_single_hop_ids": {"file": FILES["singlehop"], "sha256": src_hash["singlehop"], "counts": {k: len(v) for k, v in sh.items()},
                                                            "rule": "applies to training on these seed datasets (SQuAD 2, NQ, Zero-Shot RE, MLQA-en, T-REx); DT-004 trains on MuSiQue train only; nothing is removed from the reserved slices"}},
                "sets": {}}
    titles = {}
    sums = []
    for name in ("mq_train", "mq_rank", "mq_val", "mq_eval", "mq_pairs"):
        G = gtr if origin[name] == "train" else gdv
        rows = []
        for gi, k in enumerate(sets[name]):
            for e in G[k]:
                rows.append({**e, "set": name, "origin_split": origin[name], "order": len(rows), "group_id": f"{origin[name][0]}{k}", "group_rank": gi,
                             "n_hops": hops(e), "composing_ids": composing(e), "support_idx": [p["idx"] for p in e["paragraphs"] if p["is_supporting"]]})
        d = out / name; d.mkdir(exist_ok=True)
        txt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (d / "examples.jsonl").write_text(txt); (d / "ids.txt").write_text("".join(r["id"] + "\n" for r in rows))
        sums += [(f"{name}/examples.jsonl", sha(None, txt)), (f"{name}/ids.txt", sha(None, "".join(r["id"] + "\n" for r in rows)))]
        titles[name] = {p["title"] for r in rows for p in r["paragraphs"] if p["is_supporting"]}
        manifest["sets"][name] = {"origin": origin[name], "n_questions": len(rows), "n_groups": len(sets[name]), "hops": dict(collections.Counter(r["n_hops"] for r in rows)),
                                  "n_with_aliases": sum(bool(r["answer_aliases"]) for r in rows), "largest_group": max((len(G[k]) for k in sets[name]), default=0),
                                  "group_keys": sets[name], "examples_sha256": sums[-2][1]}
        print(f"{name:9s} {len(rows):6,} questions in {len(sets[name]):4,} groups; hops {manifest['sets'][name]['hops']}; largest group {manifest['sets'][name]['largest_group']}")
    names = list(titles)
    manifest["diagnostic_shared_support_titles"] = {f"{a}|{b}": len(titles[a] & titles[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    mtxt = json.dumps(manifest, indent=1)
    (out / "split_manifest.json").write_text(mtxt); sums.append(("split_manifest.json", sha(None, mtxt)))
    (out / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums))
    import platform, socket
    (out / "BUILD.txt").write_text(f"built_at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nhost {socket.gethostname()}\npython {platform.python_version()}\n"
                                   f"zip_sha256 {zs}\nargs {vars(args)}\n(the manifest and every data file are deterministic; this file is the only host-specific one)\n")
    print(f"train∩dev composing ids {len(overlap_ids)}; excluded train groups {len(excl_keys)}; big groups -> mq_train {[(k, len(gtr[k])) for k in big]}")
    print("shared supporting titles between sets:", manifest["diagnostic_shared_support_titles"])
    print(f"wrote {out} ({len(sums)} hashed files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
