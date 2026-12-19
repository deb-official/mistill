#!/usr/bin/env python3
"""DT-012 Part T (PLAN/DT-012-T.md): the two variants that need the teacher's forward pass (GPU, the teacher Qwen3-14B).

  rank   T-attn's descriptive head ranking: per event kind (P1, P2, P2C), each teacher head's attention mass on the
         decision region at the event rows of the stored ranked set (the region of mech.event_token_buckets: P1 the
         chapter's lines; P2 / P2C self_line, S, prefix), averaged over the rows. No patching, no margin: what the head
         attends to, not what it does. Candidate heads: every head of every layer (--layers all, default) or only the
         ranked pools' layers (--layers ranked). Writes per-shard sums; `rank-merge` turns them into the ranking.
  pass   One target pass through control pools, laid out like DT-009's (`precompute_targets.mech_targets_for` with
         `pools_ctl`, unchanged): --out = p, m and c through the control pools (full scope); --out-attn = p through the
         control pools, m and c through the ranked pools (attention scope). Control pools:
           --variant equal  the ranked top-40 of each event pool with equal weights (build_t_targets.t_equal_pools)
           --variant attn   the top-40 of the rank pass, the ranked weight profile (build_t_targets.t_attn_pools)
         The window's locus pool is kept, as in DT-009. Each note's row layout must equal the stored ranked record's.
         Then, as DT-009: scripts/dt009/splice_kept.py (--scope full / attn) copies the kept parts from the stored set
         (`..._sp`), and `build_t_targets.py guard` runs the divergence guard.

  python scripts/dt012/t_teacher_pass.py rank --ranked $A/DT-001/targets_mech_dtk --data $D/data/mimic4/dtk \\
      --traces $A/TR-008 --model $D/models/Qwen3-14B --out $A/DT-012/tattn_rank/part_0of2.json --shard 0/2 [--limit-notes 100]
  python scripts/dt012/t_teacher_pass.py rank-merge --parts $A/DT-012/tattn_rank/part_*.json --out $A/DT-012/tattn_ranking.json
  python scripts/dt012/t_teacher_pass.py pass --variant attn --ranking $A/DT-012/tattn_ranking.json \\
      --ranked $A/DT-001/targets_mech_dtk --data ... --traces ... --model ... \\
      --out $A/DT-012/targets_mech_dtk_tattn --out-attn $A/DT-012/targets_mech_dtk_tattn_attn [--shard i/n]

Prints counts and timings only; no note text, token strings or example ids.
"""
import argparse, glob, hashlib, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_t_targets as BT  # noqa: E402
from mistill import mech as M  # noqa: E402

ROW_CHUNK = 64


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ranked_cfg(ranked):
    return json.loads((Path(ranked) / "mech_config.json").read_text())


def load_inputs(ex, data, traces, manifest):
    m = manifest[ex]
    prompt = (Path(data) / ex / "prompt.txt").read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == m["prompt_sha256"][:16], "prompt hash differs from the manifest"
    return m, prompt, (Path(traces) / "examples" / ex / "trace.txt").read_text()


def event_rows_of(rec):
    """[(pos, kind, ev)] of every event row of a stored record (both phases)."""
    out = []
    for ph in rec["phases"].values():
        for (pos, pool, ev, w) in ph["rows"]:
            if int(w) == 0:
                out.append((int(pos), pool, int(ev)))
    return out


def rank_note(model, cap_layers, ids, rows, maps, n_heads, n_layers):
    """{kind: (L, H) sums of region mass} and {kind: rows} for one note. `rows` [(pos, kind, ev)], `maps` {ev: (tb, region)}."""
    from mistill.attn_capture import AttentionCapture
    positions = sorted({p for p, _, _ in rows})
    x = torch.tensor([ids], device=model.device)
    cap = AttentionCapture(model, layers=cap_layers, query_positions=positions)
    inner = getattr(model, "model", model)
    with cap.capturing(), torch.no_grad():
        inner(x)
    K = len(ids)
    masks = {}
    for ev, (tb, region) in maps.items():
        masks[ev] = torch.isin(tb, torch.tensor(region, dtype=torch.long)) if region else torch.zeros(K, dtype=torch.bool)
    sums = {k: torch.zeros(n_layers, n_heads, dtype=torch.float64) for k in BT.EVENT_KINDS}
    counts = {k: 0 for k in BT.EVENT_KINDS}
    for _, kind, _ in rows:
        counts[kind] += 1
    for layer in cap_layers:
        for i in range(0, len(rows), ROW_CHUNK):
            blk = rows[i:i + ROW_CHUNK]
            att = cap.attention_rows(layer, [p for p, _, _ in blk])                     # (H, Q, K) fp32
            km = torch.stack([masks[ev] for _, _, ev in blk]).to(att.device)             # (Q, K)
            mass = BT.head_region_mass(att, km).double().cpu()                           # (H, Q)
            for j, (_, kind, _) in enumerate(blk):
                sums[kind][layer] += mass[:, j]
            del att, km, mass
    cap.clear(); del cap, x
    return sums, counts


def cmd_rank(a):
    from attribute_heads import load_model
    from mistill.tasks import get_task
    cfg = ranked_cfg(a.ranked)
    task = get_task(cfg.get("task", "icd"))
    model, tok = load_model(a.model or cfg["model"], a.yarn_factor if a.yarn_factor is not None else cfg["yarn_factor"])
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    cap_layers = list(range(nl)) if a.layers == "all" else sorted(cfg["layers"])
    manifest = {json.loads(l)["example_id"]: json.loads(l) for l in (Path(a.data) / "manifest.jsonl").read_text().splitlines()}
    files = sorted(glob.glob(f"{a.ranked}/*.mech.pt"))
    if a.limit_notes:
        files = files[:a.limit_notes]          # before the shard: the shards split one fixed note set
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); files = files[i::n]
    sums = {k: torch.zeros(nl, nh, dtype=torch.float64) for k in BT.EVENT_KINDS}
    counts = {k: 0 for k in BT.EVENT_KINDS}
    t0 = time.time()
    for n_done, f in enumerate(files, 1):
        rec = torch.load(f, weights_only=False, map_location="cpu")
        ex = os.path.basename(f)[: -len(".mech.pt")]
        _, prompt, trace = load_inputs(ex, a.data, a.traces, manifest)
        ids, coff, base_tb = BT.note_inputs(rec, tok, prompt, trace, task, cfg.get("thinking", True))
        rows = event_rows_of(rec)
        maps = BT.event_maps(base_tb, coff, BT.mech_events(rec), rec["n_base"], [ev for _, _, ev in rows])
        s, c = rank_note(model, cap_layers, ids, rows, maps, nh, nl)
        for k in BT.EVENT_KINDS:
            sums[k] += s[k]; counts[k] += c[k]
        if n_done % 5 == 0 or n_done == len(files):
            log(f"  {n_done}/{len(files)} notes ({time.time() - t0:.0f}s); rows {counts}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"notes": len(files), "counts": counts, "n_layers": nl, "n_heads": nh, "layers": cap_layers,
                                       "ranked": str(a.ranked), "shard": a.shard, "limit_notes": a.limit_notes,
                                       "sums": {k: v.tolist() for k, v in sums.items()}}))
    log(f"rank part -> {a.out}"); return 0


def cmd_rank_merge(a):
    parts = [json.loads(Path(p).read_text()) for p in sorted(a.parts)]
    nl, nh = parts[0]["n_layers"], parts[0]["n_heads"]
    if any((p["n_layers"], p["n_heads"], p["layers"], p["ranked"], p["limit_notes"]) != (nl, nh, parts[0]["layers"], parts[0]["ranked"], parts[0]["limit_notes"]) for p in parts):
        print("FATAL: the parts differ in model, layers, ranked set or note limit"); return 1
    shards = sorted(p["shard"] for p in parts)
    n = int(shards[0].split("/")[1]) if shards[0] else 1
    if shards != sorted(f"{i}/{n}" for i in range(n)) and shards != [""]:
        print(f"FATAL: shards {shards} are not a complete i/{n} set"); return 1
    sums = {k: sum(torch.tensor(p["sums"][k], dtype=torch.float64) for p in parts) for k in BT.EVENT_KINDS}
    counts = {k: sum(p["counts"][k] for p in parts) for k in BT.EVENT_KINDS}
    ranking = BT.ranking_from_sums(sums, counts, nl, nh)
    mean = {k: (sums[k] / max(counts[k], 1)).tolist() for k in BT.EVENT_KINDS}
    Path(a.out).write_text(json.dumps({"ranking": ranking, "mean_region_mass": mean, "counts": counts,
                                       "notes": sum(p["notes"] for p in parts), "n_layers": nl, "n_heads": nh,
                                       "candidate_layers": parts[0]["layers"], "ranked": parts[0]["ranked"],
                                       "rule": "descending mean attention mass on the decision region at the event rows; ties by layer, head"}, indent=1))
    for k in BT.EVENT_KINDS:
        top = ranking[k][:40]
        print(f"{k}: {counts[k]} rows; top-40 in {len({M.parse_head(h)[0] for h in top})} layers; "
              f"mean mass of #1 {mean[k][M.parse_head(top[0])[0]][M.parse_head(top[0])[1]]:.3f}")
    print(f"ranking -> {a.out}"); return 0


def cmd_pass(a):
    from attribute_heads import load_model
    from precompute_targets import build_pools, mech_targets_for, sha16
    from mistill.intervene import out_proj_module
    from mistill.tasks import get_task
    cfg = ranked_cfg(a.ranked)
    task = get_task(cfg.get("task", "icd"))
    out, out_attn = Path(a.out), Path(a.out_attn)
    out.mkdir(parents=True, exist_ok=True); out_attn.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(f"{a.ranked}/*.mech.pt"))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/")); files = files[i::n]
    todo = [f for f in files if not ((out / os.path.basename(f)).exists() and (out_attn / os.path.basename(f)).exists())]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len(files)} notes in the shard, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(a.model or cfg["model"], cfg["yarn_factor"])
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    hs_path = a.head_sets or cfg["head_sets"]                 # the ranked set records its own cluster's paths; a box passes its own
    ls_path = a.locus_sets or cfg.get("locus_sets") or ""
    if sha16(hs_path) != cfg["head_sets_sha16"] or (ls_path and sha16(ls_path) != cfg.get("locus_sets_sha16")):
        print("FATAL: the teacher head sets differ from the ranked set's (sha16)"); return 1
    head_sets = json.loads(Path(hs_path).read_text())
    locus_sets = json.loads(Path(ls_path).read_text()) if ls_path else None
    pools, raw = build_pools(head_sets, locus_sets, cfg["k"], cfg["tau_scale"], nl, nh, device=model.device, task=task)
    if any(set(raw[k]) != set(cfg["pools"][k]) or any(abs(raw[k][h] - cfg["pools"][k][h]) > 1e-12 for h in raw[k]) for k in raw):
        print("FATAL: the ranked pools rebuilt here differ from the ranked set's recorded pools"); return 1
    if a.variant == "equal":
        raw_ctl = BT.t_equal_pools(raw)
    else:
        rk = json.loads(Path(a.ranking).read_text())
        raw_ctl = BT.t_attn_pools(raw, rk["ranking"])
    pools_ctl = {k: M.pool_tensors(w, nl, nh, device=model.device) for k, w in raw_ctl.items()}
    layers = sorted({l for p in list(pools.values()) + list(pools_ctl.values()) for l in p})
    W_by_layer = {l: out_proj_module(model, l).weight for l in layers}
    inv = task.load_inventory(Path(a.data), tok, mode=cfg["event_mode"], inventory_path=a.inventory or None)
    ns = SimpleNamespace(thinking=cfg.get("thinking", True), seed=a.seed, window=cfg["window"], site=cfg.get("site", ""))
    ctl_meta = {"dt012_t": {"variant": f"t{a.variant}", "control_kinds": list(BT.EVENT_KINDS),
                            "ranking": str(a.ranking or ""), "ranking_sha16": sha16(a.ranking) if a.ranking else ""},
                "pools_ranked": cfg["pools"], "pools": {k: {h: float(x) for h, x in w.items()} for k, w in raw_ctl.items()},
                "layers": layers, "built_from": str(a.ranked)}
    base = {k: v for k, v in cfg.items() if k not in ("pools", "layers")}
    (out / "mech_config.json").write_text(json.dumps({**base, **ctl_meta, "control_scope": "p, m and c through the control pools"}, indent=1))
    (out_attn / "mech_config.json").write_text(json.dumps({**base, **ctl_meta, "control_scope": "p through the control pools; m and c through the ranked pools"}, indent=1))
    log(f"T-{a.variant}: control pools " + ", ".join(f"{k}:{len(w)}h/{len({M.parse_head(h)[0] for h in w})}L" for k, w in raw_ctl.items())
        + f"; {len(layers)} layers captured")
    manifest = {json.loads(l)["example_id"]: json.loads(l) for l in (Path(a.data) / "manifest.jsonl").read_text().splitlines()}
    t0, n_layout = time.time(), 0
    for n_done, f in enumerate(todo, 1):
        name = os.path.basename(f); ex = name[: -len(".mech.pt")]
        stored = torch.load(f, weights_only=False, map_location="cpu")
        m, prompt, trace = load_inputs(ex, a.data, a.traces, manifest)
        rec = mech_targets_for(model, tok, prompt, trace, m.get("gold", []), inv, ns, pools, layers, W_by_layer, nh,
                               task=task, ex=ex, pools_ctl=pools_ctl)
        if rec is None or set(rec["phases"]) != set(stored["phases"]) or any(
                [tuple(k) for k in rec["phases"][ph]["keys"]] != [tuple(k) for k in stored["phases"][ph]["keys"]] for ph in stored["phases"]):
            n_layout += 1; log("  row layout differs from the stored ranked record; note not written"); continue
        rec["example_id"] = ex
        ctl = rec.pop("_ctl"); ranked = rec["phases"]
        r_all = {**rec, "phases": {ph: {**ranked[ph], **ctl[ph]} for ph in ranked}}
        r_att = {**rec, "phases": {ph: {**ranked[ph], "p": ctl[ph]["p"]} for ph in ranked}}
        for o, r in ((out_attn, r_att), (out, r_all)):          # --out last: its file is the resume marker of the pair
            torch.save(r, o / f"{name}.tmp"); (o / f"{name}.tmp").rename(o / name)
        if n_done % 10 == 0 or n_done == len(todo):
            log(f"  {n_done}/{len(todo)} ({time.time() - t0:.0f}s)")
    log(f"done; {n_layout} notes refused for a layout difference")
    return 1 if n_layout else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--ranked", required=True); r.add_argument("--data", required=True); r.add_argument("--traces", required=True)
    r.add_argument("--model", default=""); r.add_argument("--yarn-factor", type=float, default=None)
    r.add_argument("--layers", choices=["all", "ranked"], default="all"); r.add_argument("--limit-notes", type=int, default=0)
    r.add_argument("--shard", default=""); r.add_argument("--out", required=True)
    rm = sub.add_parser("rank-merge"); rm.add_argument("--parts", nargs="+", required=True); rm.add_argument("--out", required=True)
    p = sub.add_parser("pass")
    p.add_argument("--variant", choices=["equal", "attn"], required=True); p.add_argument("--ranking", default="")
    p.add_argument("--ranked", required=True); p.add_argument("--data", required=True); p.add_argument("--traces", required=True)
    p.add_argument("--model", default=""); p.add_argument("--inventory", default="")
    p.add_argument("--head-sets", default="", help="the teacher's HD-002 head_sets_contrast.json (default: the ranked set's recorded path; sha16-checked)")
    p.add_argument("--locus-sets", default="", help="the teacher's head_sets_locus.json (default: as recorded; sha16-checked)")
    p.add_argument("--seed", type=int, default=0, help="the event extractor's seed (precompute_targets' default, 0)")
    p.add_argument("--out", required=True); p.add_argument("--out-attn", required=True)
    p.add_argument("--shard", default=""); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "pass" and a.variant == "attn" and not a.ranking:
        ap.error("--variant attn needs --ranking")
    return {"rank": cmd_rank, "rank-merge": cmd_rank_merge, "pass": cmd_pass}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
