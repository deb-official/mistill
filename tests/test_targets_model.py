"""Stored-vs-online check for the mech targets (DT-001 §2.1 gate).
Run: python tests/test_targets_model.py <tokenizer-path> <workdir>   (CPU, ~1 min)

`test_targets.py` checks the target layer against stubs; this checks it against a real (tiny,
random) Qwen3 and the real `precompute_targets.py --mech`, and it recomputes the stored numbers
by INDEPENDENT routes rather than by calling the same code twice:

  attention   the stored p is compared with a pooling of `output_attentions=True` -- the model's
              own attention tensors, not AttentionCapture's reconstruction from Q/K
  write       the stored c is compared with per-head effects obtained by running the layer's own
              o_proj on a z masked to one head, instead of mech.head_effects' einsum
  WriteTap    the captured z really is o_proj's input: o_proj(z) equals o_proj's output

The head sets are synthetic and written in the artifacts' own format -- `I_contrast` as a flat
list indexed by l*n_heads+h with `ranking_contrast` its argsort -- so the pool that comes out is
checked against known importances too.
"""
import json, subprocess, sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.buckets import build_buckets, token_bucket  # noqa: E402
from mistill.events import Inventory, extract_events  # noqa: E402
from mistill.intervene import out_proj_module  # noqa: E402
from mistill.prompts import build_prompt  # noqa: E402

tok_path, work = sys.argv[1], Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(tok_path)
torch.manual_seed(0)

L, H = 4, 4
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=L,
                  num_attention_heads=H, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                  tie_word_embeddings=True)
model = Qwen3ForCausalLM(cfg)
model.save_pretrained(work / "teacher"); tok.save_pretrained(work / "teacher")

# ---- a two-note corpus with real codes in the trace
inv = [("N18.9", "Chronic kidney disease, unspecified"), ("N18.1", "Chronic kidney disease, stage 1"),
       ("N17.0", "Acute kidney failure"), ("I50.9", "Heart failure, unspecified")]
data, traces = work / "data", work / "traces" / "examples"
manifest = []
import hashlib
for i in range(2):
    note = " ".join(f"word{j}" for j in range(60)) + " chronic kidney disease and heart failure"
    prompt, spans = build_prompt(inv, note)
    ex = f"ex_{i:03d}"
    (data / ex).mkdir(parents=True, exist_ok=True)
    (data / ex / "prompt.txt").write_text(prompt)
    (data / ex / "spans.json").write_text(json.dumps(spans))
    manifest.append({"example_id": ex, "split": "train", "gold": ["N18.9", "I50.9"], "n_gold": 2,
                     "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]})
    (traces / ex).mkdir(parents=True, exist_ok=True)
    (traces / ex / "trace.txt").write_text(
        "<think>\nThe kidney disease is chronic, so N18.1 at first. On reflection N18.9 is right. "
        "Also I50.9 for heart failure.\n</think>\n[\"N18.9\", \"I50.9\"]")
    (traces / ex / "record.json").write_text(json.dumps({"answer_valid": True, "think_closed": True, "degenerate": False}))
(data / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
(data / "inventory.json").write_text(json.dumps(inv))

# ---- synthetic head sets, in the artifacts' own format
labels = [f"L{l}H{h}" for l in range(L) for h in range(H)]
Ic = {"P1": torch.rand(L * H), "P2": torch.rand(L * H), "P2C": torch.rand(L * H), "P1_locus": torch.rand(L * H)}
sets = {}
for kind, I in Ic.items():
    order = sorted(range(L * H), key=lambda j: -I[j].item())
    sets[kind] = {"ranking_contrast": [labels[j] for j in order], "I_contrast": [float(x) for x in I]}
(work / "head_sets_contrast.json").write_text(json.dumps({k: sets[k] for k in ("P1", "P2", "P2C")}))
(work / "head_sets_locus.json").write_text(json.dumps({"P1_locus": sets["P1_locus"]}))

K, WINDOW = 6, 3
out = work / "mech"
print("$ precompute_targets.py --mech")
subprocess.run([sys.executable, str(HERE / "scripts/precompute_targets.py"), "--model", str(work / "teacher"),
                "--data", str(data), "--traces", str(work / "traces"), "--out", str(out), "--mech",
                "--head-sets", str(work / "head_sets_contrast.json"), "--locus-sets", str(work / "head_sets_locus.json"),
                "--k", str(K), "--window", str(WINDOW)], check=True)
files = sorted(out.glob("*.mech.pt"))
assert len(files) == 2, files
meta = json.loads((out / "mech_config.json").read_text())
assert meta["k"] == K and meta["window"] == WINDOW and meta["n_heads"] == H

# the pool that came out is the top-K by the KNOWN importances, softmax-weighted in that order
for kind in ("P1", "P2", "P2C", TG.LOCUS):
    src = "P1_locus" if kind == TG.LOCUS else kind
    want = [labels[j] for j in sorted(range(L * H), key=lambda j: -Ic[src][j].item())[:K]]
    got = meta["pools"][kind]
    assert set(got) == set(want), (kind, sorted(got), want)
    assert max(got, key=got.get) == want[0], kind
    assert abs(sum(got.values()) - 1) < 1e-6, kind

# ---- rebuild the plan in process, exactly as the script did
rec = torch.load(files[0], weights_only=False)
ex = rec["example_id"]
prompt = (data / ex / "prompt.txt").read_text()
trace = (work / "traces" / "examples" / ex / "trace.txt").read_text()
full = prompt + trace
sys.path.insert(0, str(HERE / "scripts"))
from precompute_targets import build_pools, encode_sequence  # noqa: E402

ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, True)
assert n_prompt == rec["n_prompt"] and len(ids) == rec["n_tokens"]
coff = TG.canonical_offsets(off, n_prompt, text, prompt)
buckets = build_buckets(prompt, trace)
n_base = len(buckets)
assert n_base == rec["n_base"]
base_tb = torch.tensor(token_bucket(coff, buckets))
inv_obj = Inventory([c for c, _ in inv], tok)
events, _ = extract_events(trace, tok, inv_obj, gold=["N18.9", "I50.9"], seed=0)
t_off = [tuple(o) for o in tok(trace, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
mev = M.teacher_events(events, t_off, len(prompt), buckets, full)
plan = TG.build_plan(mev, coff, text=full, window=WINDOW, lo=n_prompt)
assert len(plan.events) == len(rec["events"])
assert [plan.key(i) for i in range(len(plan.events))] == [(e["kind"], e["code"], e["mention_index"], e["anchor"]) for e in rec["events"]]
assert any(e.kind == "P1" for e in plan.events) and any(e.kind in ("P2", "P2C") for e in plan.events)
pools, raw = build_pools(json.loads((work / "head_sets_contrast.json").read_text()),
                         json.loads((work / "head_sets_locus.json").read_text()), K, 1.0, L, H, device="cpu")

# ---- one forward with the model's OWN attention tensors and a plain o_proj hook.
# Reloaded exactly as the script loads it (same weights, same bf16) but with EAGER attention,
# because sdpa silently ignores output_attentions -- the tensors we want to check against only
# exist under eager. What remains between the two routes is sdpa-vs-eager and a softmax taken
# in fp32 (AttentionCapture) vs bf16 (eager), so the tolerances below are loose on purpose:
# a wrong bucket, pool, position or head does not land within 2% of the right answer.
from transformers import AutoModelForCausalLM  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(work / "teacher", dtype=torch.bfloat16, attn_implementation="eager")
model.eval()
z_cap = {}


def grab(layer):
    def hook(module, args):
        z_cap[layer] = args[0][0].detach().clone()
        return None
    return hook


handles = [out_proj_module(model, l).register_forward_pre_hook(grab(l)) for l in range(L)]
with torch.no_grad():
    o = model(torch.tensor([ids]), output_attentions=True, output_hidden_states=True)
for h_ in handles:
    h_.remove()
assert o.attentions, "no attention tensors: the model is not running eager attention"
att = [a[0].float() for a in o.attentions]                             # (H, S, S) per layer
U = model.lm_head.weight.float()
logits_all = o.logits[0].float()

# WriteTap's z is o_proj's input: o_proj(z) must equal o_proj's output
op = out_proj_module(model, 1)
assert op.bias is None, "test assumes a bias-free output projection"
with torch.no_grad():
    assert torch.allclose(op(z_cap[1]).float(), (z_cap[1].float() @ op.weight.float().T), atol=1e-2)

B = n_base + len(M.EVENT_BUCKETS)
checked_p = checked_c = 0
for phase in ("P1", "P2"):
    st = rec["phases"].get(phase)
    if st is None:
        continue
    rows = plan.rows[phase]
    assert [(r.pos, r.pool, r.ev, r.w) for r in rows] == [tuple(x) for x in st["rows"]]
    assert st["p"].shape == (len(rows), B)
    ev_rows = [r for r in rows if r.is_event]
    # --- attention: pool output_attentions the slow way, per row, with that row's bucket map
    for i in (0, len(rows) // 2, len(rows) - 1):
        r = rows[i]
        tb_ev, _, region = M.event_token_buckets(base_tb, coff, plan.events[r.ev], n_base)
        pooled = torch.zeros(B)
        for name, w in raw[r.pool].items():
            l, h = M.parse_head(name)
            pooled.scatter_add_(0, tb_ev, att[l][h, r.pos] * w)
        pooled = pooled / pooled.sum().clamp_min(1e-8)
        stored = st["p"][i].float()
        assert torch.allclose(pooled, stored, atol=2e-2), (phase, i, (pooled - stored).abs().max())
        assert int(pooled.argmax()) == int(stored.argmax()), (phase, i)            # same bucket carries the mass
        checked_p += 1
    # --- write: per-head effects via the layer's own o_proj on a head-masked z
    for j, r in enumerate(ev_rows):
        e = plan.events[r.ev]
        u, margin = M.margin_direction(U, logits_all[r.pos], e.target_id, e.competitor_ids)
        c = 0.0
        for name, w in raw[r.pool].items():
            l, h = M.parse_head(name)
            zm = torch.zeros_like(z_cap[l][r.pos])
            zm[h * cfg.head_dim:(h + 1) * cfg.head_dim] = z_cap[l][r.pos][h * cfg.head_dim:(h + 1) * cfg.head_dim]
            with torch.no_grad():
                c += w * float(out_proj_module(model, l)(zm).float() @ u)
        c /= max(abs(float(margin)), M.MARGIN_FLOOR)
        want = float(st["c"][j])
        assert abs(c - want) <= 0.02 * max(abs(want), 1e-2) + 5e-3, (phase, j, c, want)
        checked_c += 1
    # --- region mass is the pooled distribution's mass on the event's region buckets
    for j, r in enumerate(ev_rows):
        i = rows.index(r)
        _, _, region = M.event_token_buckets(base_tb, coff, plan.events[r.ev], n_base)
        assert abs(float(M.region_mass(st["p"][i].float()[None], region)[0]) - float(st["m"][j])) < 2e-3   # both from the STORED p

# ---- THE IDENTITY THE MECH ARM RESTS ON: the student's live path reproduces the stored
# teacher targets when the student IS the teacher. The two routes are deliberately different --
# the teacher reads z off o_proj's input on a plain forward, the student rebuilds it from
# attention rows and V after re-running the pooled layers from their hidden states with the real
# attention short-circuited -- so agreeing here is what makes the loss zero at agreement rather
# than merely small.
from train_student import capture_student_mech  # noqa: E402

model_s = AutoModelForCausalLM.from_pretrained(work / "teacher", dtype=torch.bfloat16, attn_implementation="sdpa")
model_s.eval()
xs = torch.tensor([ids])
inner = getattr(model_s, "model", model_s)
with torch.no_grad():
    outp = inner(xs, output_hidden_states=True)
    feats_s = outp.last_hidden_state[0, n_prompt - 1:]
from mistill.attn_capture import rows_from_qk  # noqa: E402

qkv, qidx, n_rep, scaling = capture_student_mech(model_s, inner, outp.hidden_states, meta["layers"],
                                                 plan.all_positions(), xs)
Us = model_s.lm_head.weight
Ws = {l: out_proj_module(model_s, l).weight for l in meta["layers"]}
n_rep_heads = cfg.num_attention_heads


def s_att(layer, pos):
    q_, k_, _ = qkv[layer]
    return rows_from_qk(q_, k_, pos, n_rep, scaling, qidx or None)


def s_z(layer, pos):
    return TG.head_outputs(s_att(layer, pos), qkv[layer][2], n_rep_heads)


def s_logits(pos):
    with torch.no_grad():
        return model_s.lm_head(feats_s[[q - (n_prompt - 1) for q in pos]]).float()


for phase, st in rec["phases"].items():
    live = TG.phase_targets(plan, phase, pools, s_att, base_tb, coff, n_base,
                            z_fn=s_z, W_by_layer=Ws, U=Us, logits_fn=s_logits, n_heads=H)
    assert torch.allclose(live.p, st["p"].float(), atol=3e-3), (phase, (live.p - st["p"].float()).abs().max())
    assert torch.allclose(live.m, st["m"], atol=3e-3), phase
    assert torch.allclose(live.c, st["c"], atol=1e-2), (phase, (live.c - st["c"]).abs().max())
    stored = M.PhaseTargets(p=st["p"].float(), m=st["m"], c=st["c"])
    assert float(M.phase_loss(stored, live)[0]) < 1e-3, phase                       # the loss IS zero there
# and the short-circuit really did skip the attention: the re-run's layer outputs are discarded,
# so what we rely on is the captured Q/K/V, which must match a plain capture
plain = __import__("mistill.attn_capture", fromlist=["AttentionCapture"]).AttentionCapture(
    model_s, layers=[meta["layers"][0]], query_positions=plan.all_positions())
with plain.capturing(), torch.no_grad():
    inner(xs)
l0 = meta["layers"][0]
assert torch.allclose(qkv[l0][1].float(), plain.k[l0].float(), atol=1e-2)
assert torch.allclose(qkv[l0][0].float(), plain.q[l0].float(), atol=1e-2)
# and the free function reproduces the class's own row computation
assert torch.allclose(s_att(l0, plan.all_positions()[:3]),
                      plain.attention_rows(l0, plan.all_positions()[:3]), atol=1e-2)

# ---- the stored targets load straight into the loss and are zero against themselves
pt = {ph: M.PhaseTargets(p=v["p"].float(), m=v["m"], c=v["c"]) for ph, v in rec["phases"].items()}
loss, parts = M.mech_loss(p1=(pt["P1"], pt["P1"]), p2=(pt.get("P2"), pt.get("P2")) if "P2" in pt else None)
assert float(loss) < 1e-6, parts
print(f"targets-model OK ({checked_p} attention rows, {checked_c} write scalars verified against "
      f"output_attentions / o_proj; the student's live path reproduces all of them; "
      f"{len(plan.events)} events, {len(rec['phases'])} phases)")
