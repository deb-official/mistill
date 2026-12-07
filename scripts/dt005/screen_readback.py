"""DT-005 screen, additional test 2 (record §1.7): the near-miss read-back on a label-set task -- the manuscript's "contrastive heads
attend back to the near-miss named earlier", measured the way read_side.py measures it for ICD (the QK side of the causal
heads at the decision token), with a generic category map for the label-set prompt.

At every P2C event (and a seeded P2 subset for reference) the attention row at q of each panel head -- the ranked P2C top-K, the
ranked P2 top-K, the ranked P2C bottom-K and K random heads (seed 0) from a head-set file ranked on ANOTHER batch -- is summed
over what the key positions are: the emitted candidate's own list line (cand_self), the rejected alternative's line (cand_alt),
the other candidate lines, the document, the instruction, the chat template / sink, the alternative's earlier namings in the
reasoning (trace_alt), the emitted candidate's earlier namings (trace_self), other candidates' namings, the current item's
already-emitted tokens (trace_prefix) and prose. Lift = mass / token share of the category in context (the M2 convention:
dimensionless, 1 = attention in proportion to length). Unit = input (mean over its events), bootstrap over inputs.

Code tasks (bigcodebench*; added 2026-10-27): the prompt (stub + docstring) is `doc`, the instruction `instr`; cand_self / cand_alt are
the emitted API X / the alternative Y written module-qualified in the PROMPT; trace_self / trace_alt / trace_other_cand their earlier
module-qualified mentions in the trace (aliases from the final code's imports; the current mention excluded); --site keeps one site.

  python scripts/dt005/screen_readback.py --task eurlex --model $D/models/Qwen3-14B --data $D/data/eurlex57k/screen/b1 \
      --run-dir $A/DT-005/eurlex/TR-b1 --sets $A/DT-005/eurlex/HD-rank-b0/head_sets_contrast.json --out $A/DT-005/eurlex/READBACK_b1
  python scripts/dt005/screen_readback.py --task bigcodebench_tci --site trace --model $D/models/Qwen3-14B --data $D/data/bigcodebench/screen/b1 \
      --run-dir $A/DT-005/bigcodebench/TR-b1 --sets $A/DT-005/bigcodebench_tci/HD-rank-b0/head_sets_contrast_trace.json --out $A/DT-005/bigcodebench_tci/READBACK_b1
"""
import re
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[2] / "src"))
from attribute_heads import build_sequence, load_model, log                 # noqa: E402
from knockin_bins import head_index                                          # noqa: E402
from mistill.attn_capture import AttentionCapture                            # noqa: E402
from mistill.events import encode_with_offsets                               # noqa: E402
from mistill.tasks import TASK_NAMES, get_task                               # noqa: E402
from mistill.tasks import bigcodebench as bcb                                # noqa: E402

CATS = ["sink_template", "cand_header", "cand_self", "cand_alt", "cand_other", "doc", "instr",
        "trace_self", "trace_alt", "trace_other_cand", "trace_prefix", "trace_prose"]
CAT = {c: i for i, c in enumerate(CATS)}


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan")]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def code_mentions(text, mods, inv):
    """(surface 'module.attr', char start, char end) of every module-qualified attribute written in `text` (aliases `mods` from the
    final code's imports, submodule paths through alias_forms), as the trace-site events read them."""
    out = []
    for mod in sorted(set(mods.values())):
        heads = bcb.alias_forms(mod, mods)
        for m in re.finditer(rf"(?<![\w.])(?:{'|'.join(re.escape(h) for h in heads)})\.({bcb._ID})\b", text):
            if inv.has_attr(mod, m.group(1)) and not inv.is_submodule(mod, m.group(1)):
                out.append((f"{mod}.{m.group(1)}", m.start(), m.end()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--sets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=40); ap.add_argument("--max-p2", type=int, default=10); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--yarn-factor", type=float, default=1.0); ap.add_argument("--site", default="", help="only events of this site (code tasks: trace | final)")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    task = get_task(args.task)
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if (run / "examples" / m["example_id"] / "trace.txt").exists()][: args.limit or None]
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    sets = json.loads(Path(args.sets).read_text())
    rk = {k: [head_index(x, H) for x in sets[k]["ranking_contrast"]] for k in ("P2", "P2C") if k in sets}
    rnd = list(np.random.default_rng(0).choice(L * H, size=args.k, replace=False))
    panel = {"P2C_top": rk["P2C"][: args.k], "P2_top": rk["P2"][: args.k], "P2C_bottom": rk["P2C"][-args.k:], "random": [int(x) for x in rnd]}
    heads = sorted({h for v in panel.values() for h in v})
    inv = task.load_inventory(data, tok)
    code_task = not hasattr(task, "cfg")                                    # bigcodebench*: no candidate list; the answer is code
    per_input = []
    for m in man:
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (run / "examples" / ex / "trace.txt").read_text()
        ctx = task.example_context(inv, ex)
        events, summ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
        if args.site:
            events = [e for e in events if (getattr(e, "site", "") or "") == args.site]
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 1)
        p2c = [e for e in events if e.kind == "P2C"]; p2 = [e for e in events if e.kind == "P2"]
        if len(p2) > args.max_p2:
            p2 = [p2[i] for i in sorted(rng.choice(len(p2), size=args.max_p2, replace=False))]
        sel = p2c + p2
        if not p2c:
            continue
        ids, n_prompt = build_sequence(tok, prompt, trace)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = text.index(prompt); offs = enc["offset_mapping"]
        sp = task.spans_from_prompt(prompt)
        pcat = np.full(n_prompt, CAT["sink_template"], dtype=np.int8)
        owner = {}
        def mark(span, c):
            a, b = p0 + span[0], p0 + span[1]
            idx = [i for i, (s, e) in enumerate(offs) if s < b and e > a]
            pcat[idx] = c
            return idx
        _, toffs = encode_with_offsets(tok, trace)
        mentions = []                                                       # (surface, trace token indices, code: char span) of every naming
        if code_task:
            mark(sp["code"], CAT["doc"]); mark(sp["instr"], CAT["instr"])
            span = bcb.final_code_span(trace)
            mods, _ = bcb.import_maps(trace[span[0]:span[1]], ctx) if span else ({}, {})
            for surf, a0, b0 in code_mentions(prompt[sp["code"][0]:sp["code"][1]], mods, ctx):
                for i in mark((a0, b0), CAT["cand_other"]):
                    owner[i] = surf
            for surf, a0, b0 in code_mentions(trace, mods, ctx):
                mentions.append((surf, [i for i, (a, b) in enumerate(toffs) if a < b0 and b > a0], (a0, b0)))
        else:
            mark((0, len(task.cfg.cand_header)), CAT["cand_header"])
            for surf, span in sp["cand"].items():
                for i in mark(span, CAT["cand_other"]):
                    owner[i] = surf
            mark(sp["doc"], CAT["doc"]); mark(sp["instr"], CAT["instr"])
            cut = trace.rindex("</think>") if "</think>" in trace else len(trace)
            for s, e, ci, form in task.namings(trace[:cut], ctx):
                if form != "bare":
                    mentions.append((ctx[ci]["surface"], [i for i, (a, b) in enumerate(toffs) if a < e and b > s], None))
        qpos = sorted({n_prompt + e.q for e in sel})
        cap = AttentionCapture(model, layers=sorted({h // H for h in heads}), query_positions=qpos)
        with torch.no_grad(), cap.capturing():
            model(input_ids=ids.to(model.device), logits_to_keep=1)
        rows = {g: [] for g in panel}
        for e in sel:
            qa = n_prompt + e.q
            cat = np.full(qa + 1, CAT["trace_prose"], dtype=np.int8)
            cat[:n_prompt] = pcat
            for i, surf in owner.items():
                if surf == e.code:
                    cat[i] = CAT["cand_self"]
                elif e.kind == "P2C" and surf == e.sibling:
                    cat[i] = CAT["cand_alt"]
            q_char0 = toffs[e.q][1] - e.char_index                         # the current item's first character (trace coords)
            for surf, toks, c_span in mentions:
                if c_span is not None and c_span[1] > q_char0:              # code: the current mention (or a later one) is no prior naming;
                    if c_span[0] < q_char0:                                 # the current one's module qualifier is the item's prefix
                        cat[[n_prompt + t for t in toks if t <= e.q]] = CAT["trace_prefix"]
                    continue
                tt = [n_prompt + t for t in toks if n_prompt + t <= qa]
                c = CAT["trace_self"] if surf == e.code else CAT["trace_alt"] if (e.kind == "P2C" and surf == e.sibling) else CAT["trace_other_cand"]
                cat[tt] = c
            pre = [n_prompt + i for i, (a, b) in enumerate(toffs) if b > q_char0 and i <= e.q]   # a leading-space token counts
            cat[pre] = CAT["trace_prefix"]
            ct = torch.as_tensor(cat, device=model.device, dtype=torch.long)
            share = np.bincount(cat, minlength=len(CATS)) / len(cat)
            for g, hs in panel.items():
                mass = np.zeros(len(CATS))
                for h in hs:
                    row = cap.attention_row(h // H, h % H, qa, device=model.device).float()
                    mass += torch.bincount(ct, weights=row, minlength=len(CATS)).cpu().numpy()
                mass /= len(hs)
                rows[g].append({"kind": e.kind, "mass": mass.tolist(), "share": share.tolist()})
        cap.clear(); del cap
        torch.cuda.empty_cache()
        rec = {"input": ex, "n_p2c": len(p2c), "n_p2": len(p2), "rows": rows, "seconds": round(time.time() - t0, 1)}
        (out / f"{ex}.json").write_text(json.dumps(rec))
        per_input.append(rec)
        log(f"{ex}: {len(p2c)} P2C / {len(p2)} P2 events, {rec['seconds']}s")
    # aggregate: per input, mean over its P2C (or P2) events; lift = mass / share (NaN where the category is absent)
    summary = {"cats": CATS, "panel_sizes": {g: len(v) for g, v in panel.items()}, "n_inputs": len(per_input), "by_kind": {}}
    for kind in ("P2C", "P2"):
        res = {}
        for g in panel:
            vals = {c: [] for c in CATS}; lifts = {c: [] for c in ("cand_alt", "trace_alt", "cand_self", "trace_self")}
            for rec in per_input:
                rs = [r for r in rec["rows"][g] if r["kind"] == kind]
                if not rs:
                    continue
                mm = np.mean([r["mass"] for r in rs], 0)
                for c in CATS:
                    vals[c].append(float(mm[CAT[c]]))
                for c in lifts:
                    ls = [r["mass"][CAT[c]] / r["share"][CAT[c]] for r in rs if r["share"][CAT[c]] > 0]
                    lifts[c].append(float(np.mean(ls)) if ls else float("nan"))
            res[g] = {"mass": {c: boot(v) for c, v in vals.items()}, "lift": {c: boot(v) for c, v in lifts.items()}}
        # the paired contrast the manuscript's sentence needs: P2C heads vs random heads, same events, alternative's mass
        diffs = {}
        for c in ("cand_alt", "trace_alt"):
            d = []
            for rec in per_input:
                a = [r for r in rec["rows"]["P2C_top"] if r["kind"] == kind]; b = [r for r in rec["rows"]["random"] if r["kind"] == kind]
                if a and b:
                    d.append(float(np.mean([r["mass"][CAT[c]] for r in a]) - np.mean([r["mass"][CAT[c]] for r in b])))
            diffs[c] = {"P2C_top_minus_random": boot(d), "inputs_higher": int(sum(x > 0 for x in d)), "n": len(d)}
        res["paired"] = diffs
        summary["by_kind"][kind] = res
    (out / "READBACK.json").write_text(json.dumps(summary, indent=1))
    f = lambda t: f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"
    lines = [f"# Near-miss read-back — {args.task}{' (site ' + args.site + ')' if args.site else ''}, {run.name}, heads ranked on {Path(args.sets).parent.name} (k = {args.k}; {len(per_input)} inputs with P2C)\n",
             "| events | panel | mass on alt line | mass on alt namings | lift alt line | lift alt namings | mass on own line | mass on own namings |", "|---|---|---|---|---|---|---|---|"]
    for kind in ("P2C",):
        for g in panel:
            r = summary["by_kind"][kind][g]
            lines.append(f"| {kind} | {g} | {f(r['mass']['cand_alt'])} | {f(r['mass']['trace_alt'])} | {f(r['lift']['cand_alt'])} | {f(r['lift']['trace_alt'])} | "
                         f"{f(r['mass']['cand_self'])} | {f(r['mass']['trace_self'])} |")
    for c, d in summary["by_kind"]["P2C"]["paired"].items():
        lines.append(f"\nP2C top − random, mass on {c}: {f(d['P2C_top_minus_random'])}; higher on {d['inputs_higher']}/{d['n']} inputs")
    (out / "READBACK.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
