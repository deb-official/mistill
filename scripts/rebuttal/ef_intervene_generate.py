#!/usr/bin/env python3
"""DT-003 A1, the causal half: free generation under HF forwards with the two interventions, their controls and the
HF clean / sham baselines, on the approved cases. Memo A1 §1.4; PLAN §1.2. Nothing here is compared with the vLLM
path: every arm of this script, clean included, runs through mistill.hfgen (model.generate with the per-row
(case index, sample) seeds of ef_common.sample_seed -- the same key as the behavioural half).

Interventions, per nominated head set S (--set name=L30H11,L38H39 | name=@<head_sets_contrast.json>:P2C:40):
  clean         no intervention (once per case x condition; shared by every set)
  sham          KeyMask: S loses the condition's SHAM key positions (spans.json 'sham': other-chapter clinical words,
                token-count-matched to the evidence) at every query step of the generation
  target        KeyMask: S loses the EVIDENCE key positions (spans.json 'evidence': the A / B-distinguishing words of
                that condition's note; static prompt positions)
  randheads_d   KeyMask: layer / count-matched random heads (draw d; a different head of the same layer per head of
                S, seeded, recorded) lose the evidence positions
  necessity     all-position mean-ablation of S (HeadTap.ablating; reference means from --ref-means, computed once on
                development prompts by --compute-reference-means and saved with their provenance; prefill included)
  randsets_d    the same for layer / count-matched random sets (3 draws by default; selection recorded)
Regime (--regime): `decode` (default) = the key mask acts at every query step of the generation, i.e. every forward
inside generate (the last prompt token onwards: q_from = T - 1), the prompt's own queries untouched, so the clean
prompt cache is prefilled once per case x condition and re-used by every KeyMask arm; `prefill` additionally masks
the prompt's own queries (chunked prefill under the mask, --prefill-chunk). The whole-generation vs emission-local
decision is the pilot's; the regime is recorded with every output.
Random draws (--draw-protocol, ef_draws.py; DT-004 E16): protocol 2 (default from 2026-10-23) seeds every (set, kind,
draw) from a sha256 of its full key; protocol 1 is the DT-003 rule (the last eight bytes of the key, identical for every
set name) and is accepted only to resume a protocol-1 directory. `draw_protocol` and `selection_hash` are recorded in
selection.json and config.json; a resume into a directory whose stored sets, draws or decoding key differ is REFUSED
(ef_draws.check_resume) -- new draws go to a new --out.

Layout: <out>/clean/<cond>/generations/<case>__s<k>.txt (+ gen_meta.jsonl), <out>/<set>/<arm>/<cond>/...,
<out>/selection.json (sets, random draws, per-case position counts), <out>/timing.jsonl (prefill and generation
wall per arm: the throughput benchmark), <out>/config.json. Resumable per (arm, cond, case); --stop-after starts no
new generation past the budget. ef_score.py / read_ef.py score these dirs like any arm. Prints counts only.

  python scripts/rebuttal/ef_intervene_generate.py --model $D/models/Qwen3-14B --yarn-factor 4.0 --compute-reference-means \
      --ref-data $D/data/mimic4/tr006k --ref-run $D/artifacts/TR-007 --ref-cases $A/smoke_dev3/cases.jsonl --ref-means $A/smoke_dev3/ref_means/teacher.pt
  python scripts/rebuttal/ef_intervene_generate.py --model $D/models/Qwen3-14B --yarn-factor 4.0 --data-root $D/data/mimic4 \
      --set-prefix ef_smoke3 --cases $A/smoke_dev3/cases.jsonl --n-samples 2 --out $A/smoke_dev3/hf/teacher \
      --set named=L30H11,L38H39 --set top40=@$D/artifacts/HD-002/head_sets_contrast.json:P2C:40 --ref-means $A/smoke_dev3/ref_means/teacher.pt
"""
import argparse, json, os, re, signal, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ef_common import CONDS, load_cases, load_jsonl, sample_seed, set_dir      # noqa: E402
from ef_draws import CURRENT, LEGACY, ResumeMismatch, build_draws, check_resume, config_key, selection_hash   # noqa: E402
import ef_claims                                                                 # noqa: E402
from attribute_heads import build_sequence, load_model, log                     # noqa: E402
from evidence_edit import prompt_offsets                                        # noqa: E402
from mistill import hfgen                                                       # noqa: E402
from mistill.intervene import HeadTap, load_reference_means, save_reference_means   # noqa: E402
from mistill.keymask import KeyMask                                             # noqa: E402


def parse_head(s):
    m = re.fullmatch(r"L(\d+)H(\d+)", s.strip())
    return (int(m.group(1)), int(m.group(2)))


def lab(lh):
    return f"L{lh[0]}H{lh[1]}"


def parse_set(spec):
    """name=L30H11,L38H39  or  name=@<json>:<KIND>:<K>  ->  (name, [(l, h)], source)"""
    name, body = spec.split("=", 1)
    if body.startswith("@"):
        path, kind, k = body[1:].rsplit(":", 2)
        sets = json.loads(Path(path).read_text())
        heads = [parse_head(x) for x in sets[kind]["ranking_contrast"][: int(k)]]
        return name, heads, {"file": path, "kind": kind, "k": int(k)}
    return name, [parse_head(x) for x in body.split(",") if x.strip()], {"named": body}


def span_tokens(offs, spans):
    import bisect
    starts = [a for a, _ in offs]
    out = set()
    for c0, c1 in spans:
        t = max(bisect.bisect_right(starts, c0) - 1, 0)
        while t < len(offs) and offs[t][0] < c1:
            if offs[t][1] > c0:
                out.add(t)
            t += 1
    return sorted(out)


def km_spec(heads, positions):
    spec = {}
    for l, h in heads:
        spec.setdefault(l, []).append((h, positions))
    return spec


def compute_reference_means(args, model, tok, tap):
    """Means of every head's output over every position of the development sequences (chat-templated prompt + the
    teacher's trace, as every instrument prefills them), accumulated under HeadTap.capturing_mean, saved with the
    provenance (which examples, how many positions each)."""
    data, run = Path(args.ref_data), Path(args.ref_run)
    man = load_jsonl(data / "manifest.jsonl")
    if args.ref_cases:
        keep = {c["example_id"] for c in load_cases(args.ref_cases)}
        man = [m for m in man if m["example_id"] in keep]
    if args.ref_limit:
        man = man[: args.ref_limit]
    tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    prov = {"model": args.model, "yarn_factor": args.yarn_factor, "data": str(data), "run": str(run), "positions": "prompt+trace (every token)",
            "examples": [], "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    for m in man:
        ex = m["example_id"]
        prompt = (data / ex / "prompt.txt").read_text()
        tp = run / "examples" / ex / "trace.txt"
        trace = tp.read_text() if tp.exists() else ""
        ids, n_p = build_sequence(tok, prompt, trace)
        ids = ids.to(model.device)
        with torch.no_grad(), tap.capturing_mean():
            step = args.prefill_chunk or ids.shape[1]
            cache = None
            from transformers import DynamicCache
            cache = DynamicCache(config=model.config)
            for a in range(0, ids.shape[1], step):
                model(input_ids=ids[:, a:a + step], past_key_values=cache, use_cache=True, logits_to_keep=1)
        del cache
        prov["examples"].append({"example_id": ex, "n_prompt_tokens": int(n_p), "n_tokens": int(ids.shape[1])})
        log(f"  ref means: {ex} {ids.shape[1]:,} tokens (cum. positions {tap.mean_n:,})")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    prov["n_positions"] = int(tap.mean_n); prov["n_examples"] = len(prov["examples"]); prov["wall_s"] = round(time.time() - t0, 1)
    Path(args.ref_means).parent.mkdir(parents=True, exist_ok=True)
    save_reference_means(args.ref_means, tap.reference_means(), prov)
    Path(args.ref_means).with_suffix(".json").write_text(json.dumps(prov, indent=1))
    log(f"reference means: {prov['n_examples']} sequences, {prov['n_positions']:,} positions, {prov['wall_s']}s -> {args.ref_means}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--data-root", default=""); ap.add_argument("--set-prefix", default="ef_dev")
    ap.add_argument("--cases", default=""); ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--conds", default="original,flipped")
    ap.add_argument("--n-samples", type=int, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--set", action="append", default=[], help="name=L..H..,...  or  name=@head_sets_contrast.json:P2C:40 (repeatable)")
    ap.add_argument("--interventions", default="clean,sham,target,randheads,necessity,randsets")
    ap.add_argument("--random-draws", type=int, default=3)
    ap.add_argument("--draw-protocol", type=int, choices=(LEGACY, CURRENT), default=CURRENT,
                    help="random-draw seeding (ef_draws.py): 2 = sha256 of the full '<set>:<kind>:<draw>' key (default); 1 = the DT-003 "
                         "rule (last eight bytes of the key, identical across sets) -- only to resume a protocol-1 directory")
    ap.add_argument("--regime", choices=("decode", "prefill"), default="decode")
    ap.add_argument("--prefill-chunk", type=int, default=1024, help="chunked prefill size (mask-prefill regime and the reference means)")
    ap.add_argument("--ref-means", default="")
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="I/N: every N-th case starting at I (after --limit); one shard per box, merged by plan3/ef_merge_shards.py")
    ap.add_argument("--reverse", action="store_true", help="process the (sharded) case list from the end: a helper box for a straggling shard; the merge tolerates identical duplicates")
    ap.add_argument("--claim", action="store_true", help="several workers share --out: before each slot re-check its files and take an exclusive claim (ef_claims); skip done / claimed slots")
    ap.add_argument("--claim-stale", type=float, default=2700.0, help="seconds after which a claim is treated as abandoned and taken over")
    ap.add_argument("--slot-order", default="forward", choices=["forward", "reverse"], help="process the to-do slots in list order or from the end (claim workers meet forward shards)")
    ap.add_argument("--prompt-cache", choices=("reuse", "fresh"), default="reuse",
                    help="decode regime: reuse the clean prompt cache across the KeyMask arms of a (case, cond) (one prefill + snapshot; "
                         "peak memory holds two prompt caches) or prefill afresh per slot in --prefill-chunk chunks (80 GB cards; same draws, "
                         "tests 3 and 5)")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--compute-reference-means", action="store_true")
    ap.add_argument("--ref-data", default=""); ap.add_argument("--ref-run", default=""); ap.add_argument("--ref-cases", default=""); ap.add_argument("--ref-limit", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()
    # Hopper (H100 / H200): PyTorch's SDPA may dispatch to the cuDNN attention backend, whose runtime-compiled engines JIT a
    # kernel for every new KV length -- one NVRTC compile per decode step (0.2 steps/s, 100 % CPU in nvrtcCompileProgram,
    # Lambda H100 PCIe, 2026-10-17 01:50 ET). Flash / mem-efficient / math compute the same attention (the backend is an
    # implementation detail, not a pre-registered choice), so cuDNN is switched off before any forward.
    torch.backends.cuda.enable_cudnn_sdp(False)
    log(f"sdpa backends: flash {torch.backends.cuda.flash_sdp_enabled()}, mem_efficient {torch.backends.cuda.mem_efficient_sdp_enabled()}, "
        f"math {torch.backends.cuda.math_sdp_enabled()}, cudnn {torch.backends.cuda.cudnn_sdp_enabled()}")
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    km = KeyMask(model); km.attach()
    log(f"model loaded in {time.time() - t_start:.0f}s: {model.config.num_hidden_layers} layers x {tap.n_heads} heads; device {model.device}")
    if args.compute_reference_means:
        assert args.ref_data and args.ref_run and args.ref_means, "--ref-data, --ref-run, --ref-means"
        compute_reference_means(args, model, tok, tap)
        return 0
    assert args.data_root and args.cases and args.out, "--data-root, --cases, --out"
    conds = [c for c in args.conds.split(",") if c]
    inter = [x for x in args.interventions.split(",") if x]
    cases = load_cases(args.cases, args.ledger or None, args.accepted_only)
    if args.limit:
        cases = cases[: args.limit]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/")); assert 0 <= si < sn, args.shard
        cases = cases[si::sn]
    if args.reverse:
        cases = cases[::-1]
    man = load_jsonl(set_dir(args.data_root, args.set_prefix, conds[0]) / "manifest.jsonl")
    index = {m["example_id"]: i for i, m in enumerate(man)}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sets = [parse_set(s) for s in args.set]
    need_means = any(x in inter for x in ("necessity", "randsets")) and sets
    means = None
    if need_means:
        assert args.ref_means, "--ref-means is required for necessity / randsets"
        means, prov = load_reference_means(args.ref_means, device=model.device)
        log(f"reference means from {args.ref_means}: {prov.get('n_examples')} sequences, {prov.get('n_positions'):,} positions")
    # ---- the random draws (seeded per (set, kind, draw) under --draw-protocol; recorded); a resumed run keeps the earlier
    # per-case rows and is refused when the directory's stored sets / draws / decoding key differ (ef_draws.check_resume)
    draws, sets_rec = build_draws(sets, tap.n_heads, args.random_draws, args.draw_protocol)
    key = config_key(args, args.draw_protocol)
    for attempt in range(5):                                      # a file another worker is replacing can read as unreadable: retry
        try:
            notes = check_resume(out, sets_rec, key); break
        except ResumeMismatch as e:
            if "unreadable" in str(e) and attempt < 4:
                time.sleep(3); continue
            log(str(e)); return 2
    for n_ in notes:
        log(f"  resume: {n_}")
    sel_hash = selection_hash(sets_rec, key)
    selection = {"model": args.model, "yarn_factor": args.yarn_factor, "regime": args.regime, "draw_protocol": args.draw_protocol,
                 "selection_hash": sel_hash, "sets": sets_rec, "cases": {}}
    if (out / "selection.json").exists():
        try:
            selection["cases"] = json.loads((out / "selection.json").read_text()).get("cases", {})
        except Exception:
            pass
    arms = []                                                     # (dir name under out, set name or None, kind, heads, draw)
    if "clean" in inter:
        arms.append(("clean", None, "clean", [], None))
    for name, heads, _ in sets:
        for kind in ("sham", "target", "necessity"):
            if kind in inter:
                arms.append((f"{name}/{kind}", name, kind, heads, None))
        for kind in ("randheads", "randsets"):
            if kind in inter:
                for d in range(args.random_draws):
                    arms.append((f"{name}/{kind}_d{d}", name, kind, draws[(name, kind, d)], d))
    cfg = {"model": args.model, "yarn_factor": args.yarn_factor, "regime": args.regime, "conds": conds, "n_samples": args.n_samples,
           "decoding": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "max_new_tokens": args.max_new_tokens,
                        "seed_base": args.seed_base, "seed_rule": "seed_base + 1000 * case_index + sample"},
           "interventions": inter, "random_draws": args.random_draws, "draw_protocol": args.draw_protocol, "selection_hash": sel_hash, "shard": args.shard, "claim": args.claim, "slot_order": args.slot_order, "prompt_cache": args.prompt_cache, "keymask_fast": bool(km.fast), "ref_means": args.ref_means, "arms": [a[0] for a in arms],
           "backend": "hf.generate (mistill.hfgen)", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp_cfg = out / f"config.json.tmp.{os.getpid()}"; tmp_cfg.write_text(json.dumps(cfg, indent=1)); os.replace(tmp_cfg, out / "config.json")
    todo = [(c, cond, a) for c in cases for cond in conds for a in arms
            if not all((out / a[0] / cond / "generations" / f"{c['case_id']}__s{k}.txt").exists() for k in range(args.n_samples))]
    if args.slot_order == "reverse":
        todo = todo[::-1]
    log(f"{len(cases)} cases x {len(conds)} conditions x {len(arms)} arms ({len(sets)} sets): {len(todo)} generations to do "
        f"(n = {args.n_samples} rows each); regime {args.regime}; draw protocol {args.draw_protocol}; prompt cache {args.prompt_cache}; shard {args.shard or 'none'}; "
        f"claim {args.claim}; slot order {args.slot_order}; keymask fast {km.fast}")
    owner = ef_claims.owner_tag(); n_done = n_skip = 0
    held = {"claim": None}                                       # the claim this worker holds right now (released on SIGTERM)
    def _on_term(signum, frame):                                  # Slurm's time limit: SIGTERM, then SIGKILL after KillWait (60 s on AICR)
        if held["claim"] is not None:
            ef_claims.release(held["claim"])
        log(f"signal {signum}: released {held['claim'] and held['claim'].name}; exiting (the slot is left for another worker)")
        sys.exit(143)
    if args.claim:
        signal.signal(signal.SIGTERM, _on_term)
    eos = hfgen.eos_ids(model, tok)
    pad = model.generation_config.pad_token_id if model.generation_config.pad_token_id is not None else eos[0]
    t_run = time.time()
    cur = None                                                    # (case, cond) -> prepared prompt state
    for n, (c, cond, a) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} generations -- pausing; rerun to resume"); break
        cid = c["case_id"]
        claim = None
        if args.claim:
            if ef_claims.slot_done(out, a[0], cond, cid, args.n_samples):
                n_skip += 1; continue                              # finished by another worker after this list was built
            claim = ef_claims.claim_path(out, a[0], cond, cid)
            if not ef_claims.try_claim(claim, owner, args.claim_stale):
                n_skip += 1; continue                              # another worker holds it
            held["claim"] = claim
            if ef_claims.slot_done(out, a[0], cond, cid, args.n_samples):
                ef_claims.release(claim); n_skip += 1; continue    # finished between the check and the claim
        if cur is None or cur["key"] != (cid, cond):
            d = set_dir(args.data_root, args.set_prefix, cond) / cid
            prompt = (d / "prompt.txt").read_text()
            sp = json.loads((d / "spans.json").read_text())
            ids, T = build_sequence(tok, prompt, "")
            ids = ids.to(model.device)
            offs = prompt_offsets(tok, prompt)
            ev = span_tokens(offs, sp.get("evidence", [])); sh = span_tokens(offs, sp.get("sham", []))
            seeds = [sample_seed(args.seed_base, index[cid], k) for k in range(args.n_samples)]
            cur = {"key": (cid, cond), "ids": ids, "T": int(T), "ev": ev, "sh": sh, "seeds": seeds, "snap": None, "cache": None}
            selection["cases"].setdefault(cid, {})[cond] = {"n_prompt_tokens": int(T), "n_evidence_pos": len(ev), "n_sham_pos": len(sh),
                                                             "case_index": index[cid], "seeds": seeds}
            if len(ev) != len(sh):
                log(f"  NOTE {cid} {cond}: evidence {len(ev)} vs sham {len(sh)} positions (build-time deficit)")
        ids, T, seeds = cur["ids"], cur["T"], cur["seeds"]
        arm_dir, sname, kind, heads, draw = a
        gdir = out / arm_dir / cond / "generations"; gdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time(); prefill_s = 0.0
        rows_ids = ids[:, :-1].expand(args.n_samples, -1)
        if kind in ("clean", "sham", "target", "randheads") and args.regime == "decode":
            if args.prompt_cache == "fresh":                       # 80 GB cards: a chunked prefill per slot, nothing kept between slots
                tp = time.time(); cache, _ = hfgen.prefill(model, rows_ids, chunk=args.prefill_chunk); prefill_s = time.time() - tp
            else:
                if cur["cache"] is None:                           # the clean prompt cache, once per (case, cond)
                    tp = time.time()
                    cache, _ = hfgen.prefill(model, rows_ids)
                    cur["cache"], cur["snap"] = cache, hfgen.snapshot(cache); prefill_s = time.time() - tp
                cache = cur["cache"]; hfgen.restore(cache, cur["snap"])
            if kind == "clean":
                res = hfgen.generate(model, ids, seeds, args.max_new_tokens, args.temperature, args.top_k, args.top_p, cache=cache, eos=eos, pad_id=pad)
            else:
                pos = cur["sh"] if kind == "sham" else cur["ev"]
                with km.masking(km_spec(heads, pos), q_from=T - 1):
                    res = hfgen.generate(model, ids, seeds, args.max_new_tokens, args.temperature, args.top_k, args.top_p, cache=cache, eos=eos, pad_id=pad)
            if args.prompt_cache == "fresh":
                del cache
        elif kind in ("sham", "target", "randheads"):              # mask-prefill regime: the prompt's queries masked too
            pos = cur["sh"] if kind == "sham" else cur["ev"]
            with km.masking(km_spec(heads, pos)):
                tp = time.time(); cache, _ = hfgen.prefill(model, rows_ids, chunk=args.prefill_chunk); prefill_s = time.time() - tp
                res = hfgen.generate(model, ids, seeds, args.max_new_tokens, args.temperature, args.top_k, args.top_p, cache=cache, eos=eos, pad_id=pad)
            del cache
        elif kind == "clean":                                      # clean under the prefill regime: same path, no mask
            tp = time.time(); cache, _ = hfgen.prefill(model, rows_ids, chunk=args.prefill_chunk); prefill_s = time.time() - tp
            res = hfgen.generate(model, ids, seeds, args.max_new_tokens, args.temperature, args.top_k, args.top_p, cache=cache, eos=eos, pad_id=pad)
            del cache
        else:                                                      # necessity / randsets: every position, prefill included
            with tap.ablating(heads, means):
                tp = time.time(); cache, _ = hfgen.prefill(model, rows_ids); prefill_s = time.time() - tp
                res = hfgen.generate(model, ids, seeds, args.max_new_tokens, args.temperature, args.top_k, args.top_p, cache=cache, eos=eos, pad_id=pad)
            del cache
        wall = time.time() - t0
        n_tok = 0
        meta_lines = []
        for k, (toks, ng, finish) in enumerate(res):
            (gdir / f"{cid}__s{k}.txt").write_text(tok.decode(toks, skip_special_tokens=True))
            n_tok += ng
            meta_lines.append(json.dumps({"example_id": cid, "sample": k, "cond": cond, "seed": seeds[k], "case_index": index[cid], "n_gen_tokens": int(ng),
                                    "finish": finish, "n_prompt_tokens": T, "arm": arm_dir, "set": sname, "kind": kind, "draw": draw,
                                    "heads": [lab(h) for h in heads], "n_heads": len(heads), "n_evidence_pos": len(cur["ev"]), "n_sham_pos": len(cur["sh"]),
                                    "regime": args.regime, "max_new_tokens": args.max_new_tokens, "yarn_factor": args.yarn_factor,
                                    "backend": "hf.generate", "keymask_fast": bool(km.fast), "prefill_s": round(prefill_s, 1), "wall_s": round(wall, 1),
                                    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        ef_claims.append_lines(out / arm_dir / cond / "gen_meta.jsonl", meta_lines)      # locked: several nodes append (NFS v3)
        ef_claims.append_lines(out / "timing.jsonl", [json.dumps({"case": cid, "cond": cond, "arm": arm_dir, "n_rows": args.n_samples, "n_prompt_tokens": T, "gen_tokens": n_tok,
                                "steps": max(r[1] for r in res), "prefill_s": round(prefill_s, 1), "wall_s": round(wall, 1),
                                "tok_per_s": round(n_tok / max(wall - prefill_s, 1e-9), 1), "steps_per_s": round(max(r[1] for r in res) / max(wall - prefill_s, 1e-9), 2)}) + "\n"])
        ef_claims.merge_json(out / "selection.json", ef_claims.merge_cases(selection))
        if claim is not None:
            ef_claims.mark_done(claim, owner); held["claim"] = None          # the claim stays as a done marker
        n_done += 1
        log(f"  [{n}/{len(todo)}] {cid} {cond} {arm_dir}: {len(heads)} heads, {len(cur['ev'])} ev / {len(cur['sh'])} sham pos; "
            f"gen tokens {[r[1] for r in res]} {[r[2] for r in res]}; prefill {prefill_s:.0f}s, wall {wall:.0f}s "
            f"({max(r[1] for r in res) / max(wall - prefill_s, 1e-9):.1f} steps/s)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ef_claims.merge_json(out / "selection.json", ef_claims.merge_cases(selection))
    log(f"done: {n_done} slots generated, {n_skip} skipped as done / claimed by other workers; {time.time() - t_run:.0f}s generation wall, {time.time() - t_start:.0f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
