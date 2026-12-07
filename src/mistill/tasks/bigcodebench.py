"""BigCodeBench (v0.1.4, `complete` split) as a registry task -- the DT-005 programming screen candidate (API selection).

Prompt: the task's `complete_prompt` (imports, signature, docstring) and a fixed instruction (v1) asking for the final, complete
program in ONE ```python block. Decisions: module-qualified API calls in that FINAL code block (site "final"; nothing in the
reasoning is an event site in v1). An attribute is identified by the module it belongs to, resolved through the final code's
own imports (`import numpy as np`, `import os.path`, `from matplotlib import pyplot as plt`; submodule chains `np.random.seed`
-> numpy.random.seed); from-imported names (`from re import search`) and calls on objects (`df.groupby`) are counted, not
events, and so is a class-qualified call (`datetime.datetime.strptime`). Qwen3's pre-tokenizer attaches the dot to the
attribute's first token (` re`, `.full`, `match`), so every attribute is encoded WITH its leading dot and the trie of a module is
over those dot-prefixed sequences:
  P2   at every token of a call's attribute where another attribute of the same module continues the same prefix
       (competitors = those attributes' tokens there) -- at k = 0 the competitors are every other attribute's first token;
  P2C  at such a call X when the REASONING (before </think>) named, earlier, a different attribute Y of the same module --
       qualified (`alias.Y` / `module.Y`, form "qualified") or as a backticked `Y` / `Y(` within 80 characters of a qualified
       mention of the module (form "near") -- at the first token where the dot-prefixed sequences of X and Y differ;
  NULL prose positions at least NULL_GAP tokens from any call token, target a random first token of the used modules'
       attributes (the calibration set).
Only a module's first call of each attribute in the final block carries events (later calls copy the decision), and a
`x.y(` inside a string literal or comment (a docstring example copied from the prompt) is not a call. A shared
namespace or token prefix is NOT evidence of competition: P2C requires the reasoning to have named Y; whether Y was a genuine
alternative is the event audit's question, not the extractor's. Parser: the last ```python block after </think>.
Scoring: execution in the sandbox (scripts/dt005/bcb/) -- `score_example` reads that result. Public data: text may be printed."""
from __future__ import annotations

import ast
import bisect
import copy
import io
import json
import random
import re
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

from .. import mech as M
from ..buckets import Bucket, _sentences
from ..events import Event, N_NULL, NULL_GAP, encode_with_offsets
from .base import TaskSpec

SPEC = TaskSpec(name="bigcodebench", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")

INSTRUCTIONS_BY_VERSION = {
    "v1": ("Complete the function above. Reason step by step, then give the final, complete, self-contained code (imports and the "
           "full function) in ONE ```python code block at the end."),
}
PROMPT_VERSION = "v1"
INSTRUCTION = INSTRUCTIONS_BY_VERSION[PROMPT_VERSION]
ADAPTER_VERSION = "v1.1"     # v1.1 (2026-10-27, integration): the frozen record's rejection condition (an alternative also called in
                             # the final code makes no P2C) + p2c_pairs in the summary for the audit sheet
NEAR_CHARS = 80              # an unqualified `Y` / Y( counts only this close to a qualified mention of the module
LINE_WINDOW = 4              # prompt lines per bucket
_FENCE_RE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)(?:\n[ \t]*```|\Z)", re.S)
_PY_FENCE_RE = re.compile(r"```[ \t]*(?:python|py|Python)[ \t]*\n(.*?)\n[ \t]*```", re.S)
_ID = r"[A-Za-z_][A-Za-z0-9_]*"


# ------------------------------------------------------------------ prompt and spans
def build_prompt(example):
    """(prompt, spans): the complete_prompt verbatim, a blank line, the instruction."""
    cp = example["complete_prompt"].rstrip("\n") + "\n"
    prompt = cp + "\n" + INSTRUCTION + "\n"
    return prompt, {"code": [0, len(cp)], "instr": [len(cp) + 1, len(cp) + 1 + len(INSTRUCTION)]}


def prompt_version_of(prompt):
    for v, ins in INSTRUCTIONS_BY_VERSION.items():
        if prompt.rstrip().endswith(ins):
            return v
    raise ValueError("prompt ends with no registered instruction version")


def spans_from_prompt(prompt):
    ins = INSTRUCTIONS_BY_VERSION[prompt_version_of(prompt)]
    i0 = prompt.rindex(ins)
    return {"code": [0, i0 - 1], "instr": [i0, i0 + len(ins)]}


def build_buckets(prompt, trace, prompt_offset=0):
    """other (index 0) | code:<w> windows of LINE_WINDOW prompt lines | instr | trace:<i> sentences."""
    sp = spans_from_prompt(prompt)
    b = [Bucket("other", "other", -1, -1)]
    c0, c1 = sp["code"]
    lines = [m for m in re.finditer(r"[^\n]*\n?", prompt[c0:c1]) if m.group(0).strip()]
    for n, w0 in enumerate(range(0, len(lines), LINE_WINDOW)):
        ws = lines[w0:w0 + LINE_WINDOW]
        b.append(Bucket(f"code:{n}", "code", c0 + ws[0].start(), c0 + ws[-1].end()))
    i0, i1 = sp["instr"]; b.append(Bucket("instr", "instr", i0, i1))
    b += _sentences(trace, len(prompt), "trace")
    if prompt_offset:
        for x in b[1:]:
            x.start += prompt_offset; x.end += prompt_offset
    return b


# ------------------------------------------------------------------ the API inventory
class ApiInventory:
    """`api_inventory.json` = {"modules": {module: [public attribute, ...]}, ...}: the attribute names each module exposes in the
    evaluation image (dir(), no leading underscore). Per module, the dot-prefixed token sequences and the prefix -> next-token map."""

    def __init__(self, modules, tok=None):
        self.modules = {m: sorted(set(a)) for m, a in modules.items()}
        self.tok = tok
        self._trie = {}

    @classmethod
    def from_file(cls, path, tok=None):
        d = json.loads(Path(path).read_text())
        return cls(d["modules"] if "modules" in d else d, tok)

    def has_module(self, m):
        return m in self.modules

    def has_attr(self, m, a):
        return a in self.modules.get(m, ())

    def is_submodule(self, m, a):
        return f"{m}.{a}" in self.modules

    def trie(self, m):
        """(ids, offs, nxt): attr -> dot-prefixed ids, attr -> char offset of each token within the attribute (the dot is char
        -1, so the first token's offset is 0), (prefix ids) -> {next id: {attrs}}."""
        if m not in self._trie:
            ids, offs, nxt = {}, {}, defaultdict(lambda: defaultdict(set))
            for a in self.modules.get(m, ()):
                seq, o = encode_with_offsets(self.tok, "." + a)
                if not seq or o[-1][1] != len(a) + 1 or o[0][0] != 0:
                    continue
                ids[a] = seq; offs[a] = [max(x - 1, 0) for x, _ in o]
                for k in range(len(seq)):
                    nxt[tuple(seq[:k])][seq[k]].add(a)
            self._trie[m] = (ids, offs, nxt)
        return self._trie[m]

    def first_ids(self, mods):
        out = set()
        for m in mods:
            ids, _, _ = self.trie(m)
            out |= {s[0] for s in ids.values()}
        return sorted(out)


# ------------------------------------------------------------------ the final code block and its imports
def split_trace(trace):
    """(reasoning end, answer start) in trace coordinates; a trace without </think> has no reasoning part."""
    if "</think>" in trace:
        i = trace.rindex("</think>")
        return i, i + len("</think>")
    return 0, 0


def final_code_span(trace):
    """(start, end) of the LAST ```python block's body after </think> (trace coordinates), or None."""
    if "<think>" in trace and "</think>" not in trace:
        return None
    _, a0 = split_trace(trace)
    ms = list(_PY_FENCE_RE.finditer(trace, a0)) or list(_FENCE_RE.finditer(trace, a0))
    if not ms:
        return None
    m = ms[-1]
    return (m.start(1), m.end(1)) if m.group(1).strip() else None


def import_maps(code, inv):
    """alias -> module (modules in the inventory, through `import a.b as c`, `import a.b`, `from a import b [as c]` when a.b is a
    module) and alias -> 'module.name' for from-imported non-module names. ast first, a line regex if the block does not parse."""
    mods, names = {}, {}
    try:
        tree = ast.parse(code)
        stmts = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    except SyntaxError:
        stmts = None
    if stmts is not None:
        for n in stmts:
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        mods[a.asname] = a.name
                    else:
                        top = a.name.split(".")[0]; mods.setdefault(top, top)
            elif n.module and n.level == 0:
                for a in n.names:
                    full = f"{n.module}.{a.name}"
                    (mods if inv.has_module(full) else names)[a.asname or a.name] = full
    else:
        for line in code.splitlines():
            m = re.match(rf"\s*import\s+({_ID}(?:\.{_ID})*)(?:\s+as\s+({_ID}))?\s*$", line)
            if m:
                mods[m.group(2) or m.group(1).split(".")[0]] = m.group(1) if m.group(2) else m.group(1).split(".")[0]
                continue
            m = re.match(rf"\s*from\s+({_ID}(?:\.{_ID})*)\s+import\s+(.+)$", line)
            if m:
                for part in m.group(2).strip("() ").split(","):
                    p = part.split(" as ")
                    nm, al = p[0].strip(), (p[1].strip() if len(p) > 1 else p[0].strip())
                    if re.fullmatch(_ID, nm or "") and re.fullmatch(_ID, al or ""):
                        full = f"{m.group(1)}.{nm}"
                        (mods if inv.has_module(full) else names)[al] = full
    return mods, names


_CALL_RE = re.compile(rf"(?<![\w.])({_ID})((?:\s*\.\s*{_ID})+)\s*\(")


def resolve(alias, chain, mods, inv):
    """(module, attr, attr char index in the chain) for alias.chain..., walking submodules; or (None, reason)."""
    m = mods.get(alias)
    if m is None:
        return None, "method"
    if not inv.has_module(m):
        return None, "unresolved_module"
    for i, part in enumerate(chain):
        if i == len(chain) - 1:
            return ((m, part, i), "ok") if inv.has_attr(m, part) else (None, "unresolved_attr")
        sub = f"{m}.{part}"
        if inv.has_module(sub):
            m = sub; continue
        return None, "class_qualified"
    return None, "unresolved_attr"


def literal_spans(code):
    """Char spans of string literals and comments (Python's own tokenizer), where a `x.y(` is text, not a call -- a docstring's
    `>>> np.random.seed(0)` is a copy of the prompt. Code the tokenizer rejects keeps no mask (counted by the caller)."""
    starts = [0]
    for line in code.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    spans = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in (tokenize.STRING, tokenize.COMMENT) or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                spans.append((starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    return spans


def code_calls(code, mods, names, inv):
    """Every call in the final code outside string literals and comments: (char start of the attribute's dot, char end of the
    attribute, module, attr) for resolved module-qualified calls, plus the census of everything else."""
    out, census = [], Counter()
    lit = literal_spans(code)
    if lit is None:
        census["untokenizable_code"] += 1; lit = []
    for m in _CALL_RE.finditer(code):
        if any(a <= m.start() < b for a, b in lit):
            census["in_literal_calls"] += 1; continue
        alias = m.group(1)
        parts = [p.strip() for p in m.group(2).split(".")[1:]]
        if alias in names:
            census["from_import_attr_calls"] += 1; continue
        r, why = resolve(alias, parts, mods, inv)
        if r is None:
            census[why + ("_calls" if not why.endswith("calls") else "")] += 1; continue
        mod, attr, _ = r
        a_end = m.end(2)
        dot = code.rindex(".", m.start(2), a_end - len(attr) + 1)
        if code[dot + 1:a_end].strip() != attr:
            census["unresolved_attr_calls"] += 1; continue
        out.append((dot, a_end, mod, attr)); census["module_qualified_calls"] += 1
    for m in re.finditer(rf"(?<![\w.])({_ID})\s*\(", code):
        if m.group(1) in names and not any(a <= m.start() < b for a, b in lit):
            census["from_import_name_calls"] += 1
    return out, census


def alias_forms(mod, mods):
    """How the final code can write `mod`: its own aliases, and parent aliases extended by the submodule path (`np` for numpy
    gives `np.random` for numpy.random), plus the module's full name."""
    out = {mod}
    for a, m in mods.items():
        if m == mod:
            out.add(a)
        elif mod.startswith(m + "."):
            out.add(a + mod[len(m):])
    return sorted(out, key=len, reverse=True)


def reasoning_mentions(text, mod, heads_raw, inv, attr_x):
    """Attributes Y != attr_x of `mod` (not submodules) named in `text`: {Y: [(start, end, form)]}; form "qualified" =
    alias.Y / module.Y, "near" = `Y` or Y( within NEAR_CHARS of a qualified mention of the module."""
    out = defaultdict(list)
    heads = [re.escape(h) for h in heads_raw]
    qual = re.compile(rf"(?<![\w.])(?:{'|'.join(heads)})\.({_ID})\b")
    qpos = []
    for m in qual.finditer(text):
        qpos.append(m.start())
        y = m.group(1)
        if y != attr_x and inv.has_attr(mod, y) and not inv.is_submodule(mod, y):
            out[y].append((m.start(1), m.end(1), "qualified"))
    if qpos:
        for m in re.finditer(rf"`({_ID})(?:\(\))?`|(?<![\w.])({_ID})\(", text):
            y = m.group(1) or m.group(2)
            if y == attr_x or not inv.has_attr(mod, y) or inv.is_submodule(mod, y) or any(s <= m.start() < e for s, e, _ in out.get(y, ())):
                continue
            if any(abs(m.start() - p) <= NEAR_CHARS for p in qpos):
                s = m.start(1) if m.group(1) else m.start(2)
                out[y].append((s, s + len(y), "near"))
    return out


# ------------------------------------------------------------------ events
# v2 (2026-10-27, the programming screen's one documented revision, after the v1 audit; frozen before its fresh batch): an alternative
# must be a callable of the same kind (not an exception / warning / exit class; not a CamelCase class against a lower-case function),
# and X and Y must be named in the reasoning within one sentence of each other, in a span that carries a contrast marker (the label-set
# ls-v2 marker list) -- the v1 pairing put every same-module name against every call (plt.show against plt.subplots).
_NONCALL_RE = re.compile(r"(?:Error|Exception|Warning|Exit|Interrupt)$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CUE_V2 = re.compile(r"\b(?:but|however|rather|instead|whereas|although|though|yet|or|than|latter|former|better|alternatively|"
                     r"more (?:specific|precise|accurate|appropriate|relevant|general|direct|directly|efficient|concise)|not|no)\b|n't\b", re.I)


def _sentence_index(text):
    starts = [0] + [m.end() for m in _SENT_SPLIT.finditer(text)]
    return starts


def extract_events(trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL, v2=False):
    """Events of one trace; `ctx` = the ApiInventory (load_inventory). Returns (events, summary). v2: the revised P2C rule."""
    inv = ctx if ctx is not None else ApiInventory({}, tok)
    if inv.tok is None:
        inv.tok = tok
    ids, offsets = encode_with_offsets(tok, trace)
    r_end, _ = split_trace(trace)
    span = final_code_span(trace)
    summary = Counter()
    events, call_tokens, p2c_pairs = [], set(), []
    used_mods, mention_n = set(), {}
    forms = Counter()
    if span:
        c0, c1 = span
        code = trace[c0:c1]
        mods, names = import_maps(code, inv)
        calls, census = code_calls(code, mods, names, inv)
        summary.update(census)
        reasoning = trace[:r_end]
        sstarts = _sentence_index(reasoning) if v2 else None
        sent_of = (lambda ch: bisect.bisect_right(sstarts, ch) - 1) if v2 else None
        seen = set()
        used_attrs = {(m_, a_) for _, _, m_, a_ in calls}            # record §1.3: an alternative also called in the final code is not rejected
        for dot, a_end, mod, attr in calls:
            s, e = c0 + dot, c0 + a_end
            toks = [i for i, (a, b) in enumerate(offsets) if a < e and b > s]
            call_tokens.update(toks)
            if (mod, attr) in seen:
                summary["repeat_calls"] += 1; continue
            seen.add((mod, attr)); used_mods.add(mod)
            t_ids, t_offs, nxt = inv.trie(mod)
            ref = t_ids.get(attr)
            ok = bool(toks) and ref is not None and offsets[toks[0]][0] == s and offsets[toks[-1]][1] == e and [ids[i] for i in toks] == ref
            if not ok or toks[0] == 0:
                summary["bad_tokenization"] += 1; continue
            code_name = f"{mod}.{attr}"
            mi = mention_n.setdefault(code_name, len(mention_n))
            heads = alias_forms(mod, mods)
            ment = reasoning_mentions(reasoning, mod, heads, inv, attr)
            x_ment = [(m.start(1), m.end(1)) for m in re.finditer(rf"(?<![\w.])(?:{'|'.join(re.escape(h) for h in heads)})\.({re.escape(attr)})\b", reasoning)]
            S = [i for i, (a, b) in enumerate(offsets) for xs, xe in x_ment if a < xe and b > xs]
            for k in range(len(ref)):
                comp = sorted(t for t, owners in nxt.get(tuple(ref[:k]), {}).items() if t != ref[k] and (owners - {attr}))
                if comp:
                    events.append(Event("P2", toks[k] - 1, ref[k], comp, code_name, mi, t_offs[attr][k], attr[:t_offs[attr][k]],
                                        False, bool(ment), tokenization_ok=True, site="final"))
            for y, occ in sorted(ment.items()):
                if (mod, y) in used_attrs:
                    summary["p2c_alt_used_in_final"] += 1; continue
                if v2:
                    if _NONCALL_RE.search(y) or (y[:1].isupper() and not attr[:1].isupper()):
                        summary["p2c_v2_noncallable"] += 1; continue
                    xs = {sent_of(a) for a, _ in x_ment}
                    ok_pair = False
                    for ys, _ye, _f in occ:
                        j = sent_of(ys)
                        for i in xs:
                            if abs(i - j) <= 1:
                                lo, hi = min(i, j), max(i, j)
                                a0 = sstarts[lo]; a1 = sstarts[hi + 1] if hi + 1 < len(sstarts) else len(reasoning)
                                if _CUE_V2.search(reasoning[a0:a1]):
                                    ok_pair = True; break
                        if ok_pair:
                            break
                    if not ok_pair:
                        summary["p2c_v2_not_weighed"] += 1; continue
                ref_y = t_ids.get(y)
                if not ref_y:
                    continue
                kd = next((k for k in range(min(len(ref), len(ref_y))) if ref[k] != ref_y[k]), None)
                if kd is None:
                    summary["prefix_pairs"] += 1; continue
                N = sorted({i for i, (a, b) in enumerate(offsets) for ys, ye, _ in occ if a < ye and b > ys})
                form = "qualified" if any(f == "qualified" for _, _, f in occ) else "near"
                forms[form] += 1
                ev = Event("P2C", toks[kd] - 1, ref[kd], [ref_y[kd]], code_name, mi, t_offs[attr][kd], attr[:t_offs[attr][kd]], False, True,
                           sibling=f"{mod}.{y}", repeat=False, S_positions=S, N_positions=N, tokenization_ok=True, site="final")
                ev.form = form
                events.append(ev)
                p2c_pairs.append({"code": code_name, "sibling": f"{mod}.{y}", "rel": form, "comention": None, "q": toks[kd] - 1,
                                  "code_gold": False, "sibling_gold": False})
    rng = random.Random(seed)
    near = set()
    for t in call_tokens:
        near.update(range(t - NULL_GAP, t + NULL_GAP + 1))
    cand = [i for i in range(1, len(ids) - 1) if i not in near]
    rng.shuffle(cand)
    firsts = inv.first_ids(sorted(used_mods)) if used_mods else []
    if len(firsts) >= 2:
        for q in sorted(cand[:n_null]):
            tid = rng.choice(firsts)
            events.append(Event("NULL", q, tid, [t for t in firsts if t != tid]))
    events.sort(key=lambda e: (-e.q, e.kind))
    pred, ok_parse = parse_answer(trace)
    out = {"n_tokens": len(ids), "adapter": ADAPTER_VERSION, "prompt_version": PROMPT_VERSION, "final_code_found": span is not None,
           "answer_valid": ok_parse, "n_code_chars": len(pred), "modules_used": sorted(used_mods),
           **{k: int(summary.get(k, 0)) for k in ("module_qualified_calls", "repeat_calls", "from_import_name_calls", "from_import_attr_calls",
                                                   "method_calls", "class_qualified_calls", "unresolved_module_calls", "unresolved_attr_calls",
                                                   "in_literal_calls", "untokenizable_code", "bad_tokenization", "prefix_pairs",
                                                   "p2c_alt_used_in_final", "p2c_v2_noncallable", "p2c_v2_not_weighed")},
           "p2c_pairs": p2c_pairs,
           "distinct_calls": len(mention_n), "P2C_forms": dict(forms),
           **{k: sum(1 for e in events if e.kind == k) for k in ("P2", "P2C", "NULL")},
           "P2_final": sum(1 for e in events if e.kind == "P2"), "P2C_final": sum(1 for e in events if e.kind == "P2C"),
           "n_P2C_with_S": sum(1 for e in events if e.kind == "P2C" and e.S_positions), "surfaces": {},
           "n_bad_tokenization": int(summary.get("bad_tokenization", 0))}            # the key attribute_heads.py logs (pinned)
    return events, out


def teacher_events(events, offsets, text_offset, buckets, text, ctx=None):
    """MechEvents: self_line = the prompt lines naming the call's attribute, sibling_lines = those naming the alternative,
    S / N = reasoning mentions, prefix = the attribute's tokens before the decision, region = self_line + S + prefix."""
    prompt = text[:text_offset]
    lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", prompt)]

    def lines_naming(name):
        a = name.rsplit(".", 1)[-1] if name else ""
        return [(s, e) for s, e in lines if a and re.search(rf"\b{re.escape(a)}\b", prompt[s:e])] if a else []
    out = []
    for e in events:
        if e.kind not in ("P2", "P2C"):
            continue
        anchor = text_offset + offsets[e.q][1]
        spans = {"self_line": lines_naming(e.code), "sibling_lines": lines_naming(e.sibling) if e.sibling else [],
                 "S": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.S_positions],
                 "N": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.N_positions]}
        spans["prefix"] = [(anchor - e.char_index - 1, anchor)] if e.char_index > 0 else []    # from the dot to the decision
        spans["region"] = spans["self_line"] + spans["S"] + spans["prefix"]
        out.append(M.MechEvent(e.kind, e.code, e.mention_index, e.char_index, anchor, e.target_id, list(e.competitor_ids),
                               {k: M._norm_spans(v) for k, v in spans.items()}))
    return out


# ------------------------------------------------------------------ parser, scorer, probe, donors, A / B
def parse_answer(text, valid=None, thinking=True, truncated=False):
    """(code, ok): the last ```python block after a closed </think> (a generation without a reasoning block: anywhere);
    truncated or unclosed -> ("", False)."""
    if truncated:
        return "", False
    span = final_code_span(text)
    if span is None:
        return "", False
    code = text[span[0]:span[1]]
    return code, bool(code.strip())


def score_example(pred, gold):
    """A thin hook: execution happens in the sandbox (scripts/dt005/bcb/); `gold` carries the task id and, once executed, the
    result ({"task_id", "passed", "status"})."""
    g = gold if isinstance(gold, dict) else {"task_id": gold}
    return {"passed": bool(g.get("passed")) if pred else False, "status": g.get("status", "unscored" if pred else "no_code")}


def aggregate(rows):
    """pass@1 over every row (a row without a sandbox result, or without code, counts as a failure; `n_scored` says how many
    carried a result)."""
    n = len(rows)
    passed = [bool(r.get("passed")) and bool(r.get("answer_valid")) for r in rows]
    return {"n": n, "pass_at_1": sum(passed) / n if n else 0.0, "n_scored": sum("passed" in r for r in rows),
            "answer_valid_rate": sum(bool(r.get("answer_valid")) for r in rows) / n if n else 0.0,
            "hit_cap_rate": sum(bool(r.get("hit_cap")) for r in rows) / n if n else 0.0,
            "mean_gen_tokens": sum(r.get("n_gen_tokens", 0) for r in rows) / n if n else 0.0,
            "per_instance": {"passed": passed}}


def degenerate(code, n_gen, cap):
    return bool(n_gen is not None and cap and int(n_gen) >= int(cap))


def probe_stats(txt, mode="answer"):
    code, ok = parse_answer(txt if mode != "answer" else "<think>\n</think>\n" + txt)
    return {"has_code": ok, "code_lines": code.count("\n") + 1 if ok else 0, "think_closed": ("</think>" in txt) if mode != "answer" else True}


def probe_summary(out):
    n = max(len(out), 1)
    return {"probe_n_notes": len(out), "probe_has_code": round(sum(bool(o["has_code"]) for o in out) / n, 2),
            "probe_code_lines": round(sum(o["code_lines"] for o in out) / n, 1),
            "probe_think_closed": round(sum(bool(o["think_closed"]) for o in out) / n, 2),
            "probe_new_tokens": round(sum(o["n_new"] for o in out) / n, 1)}


def donor_compatible(e, d):
    return d.kind == e.kind and d.target_id != e.target_id


def classify_ab(pred, A, B):
    """Evidence pairs (requirement changes): does the code call attribute A ('re.search') or B ('re.fullmatch')? By the
    attribute after a dot, so an alias does not matter."""
    def uses(x):
        a = x.rsplit(".", 1)[-1]
        return bool(re.search(rf"\.\s*{re.escape(a)}\s*\(", pred or ""))
    a, b = any(uses(x) for x in ([A] if isinstance(A, str) else A)), any(uses(x) for x in ([B] if isinstance(B, str) else B))
    return "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"


class _BCB:
    spec = SPEC
    build_prompt = staticmethod(build_prompt); spans_from_prompt = staticmethod(spans_from_prompt); build_buckets = staticmethod(build_buckets)
    extract_events = staticmethod(extract_events); teacher_events = staticmethod(teacher_events); parse_answer = staticmethod(parse_answer)
    score_example = staticmethod(score_example); aggregate = staticmethod(aggregate); probe_stats = staticmethod(probe_stats)
    probe_summary = staticmethod(probe_summary); donor_compatible = staticmethod(donor_compatible); classify_ab = staticmethod(classify_ab)
    degenerate = staticmethod(degenerate)

    @staticmethod
    def valid_set(data_dir):
        return None

    @staticmethod
    def load_inventory(data_dir, tok, mode="char", inventory_path=None):
        p = Path(inventory_path) if inventory_path else Path(data_dir) / "api_inventory.json"
        return ApiInventory.from_file(p, tok)

    @staticmethod
    def example_context(inv, example_id):
        return inv


TASK = _BCB()


class _BCB2(_BCB):
    spec = TaskSpec(name="bigcodebench_v2", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                    phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                    validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")

    @staticmethod
    def extract_events(trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL):
        ev, summ = extract_events(trace, tok, ctx, gold, seed=seed, example_id=example_id, n_null=n_null, v2=True)
        summ["adapter"] = "v2"
        return ev, summ


TASK_V2 = _BCB2()


class _BCBci(_BCB):
    """The same events and every hook as `bigcodebench` (v1.1); only the knock-in DONOR rule differs: the clinical pipeline's
    compatibility (tasks/icd.COMPATIBLE: a P2 and a P2C event may donate to each other), not the same-kind rule the QA adapter
    introduced -- programming traces carry one or two P2C events each, so same-kind donors leave half of them without one."""
    spec = TaskSpec(name="bigcodebench_ci", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                    phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                    validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")

    @staticmethod
    def donor_compatible(e, d):
        return e.kind in ("P2", "P2C") and d.kind in ("P2", "P2C") and d.target_id != e.target_id


TASK_CI = _BCBci()


def prompt_lines(prompt):
    """r1: the whitespace-stripped lines (>= 4 characters) of the task's complete_prompt -- imports, constants, signature, docstring --
    without the instruction: a reasoning line equal to one of them is a copy of the task text, not a mention."""
    for ins in INSTRUCTIONS_BY_VERSION.values():
        if ins in prompt:
            prompt = prompt[:prompt.rindex(ins)]
    return frozenset(l.strip() for l in prompt.splitlines() if len(l.strip()) >= 4)


# r1 (2026-10-27, the declared revision of the first-mention extractor after the A1 audit of bigcodebench_tci on b1, record §4.9 (g) /
# §6.5): (1) a reasoning line that reproduces a line of the task prompt verbatim (whitespace-stripped) mentions nothing -- the
# docstring copied into an unfenced code draft (type hints, parameter and doctest lines: the audit's case) or quoted in prose, and by
# the same reasoning the signature's type hints and the prompt's constants; (2) an attribute that is not a callable API in the
# evaluation image (`api_kinds.json`: a constant or data object such as np.pi, os.environ; an exception or warning class) carries no
# trace-site event, as X or as an earlier Y. An attribute's first mention is then its first mention outside (1). The final-site events
# stay v1.1's.
_NONAPI_KINDS = frozenset({"noncallable", "exception"})


def extract_events_trace_site(trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL, r1=False):
    """`bigcodebench_t` (the screen's additional test, 2026-10-27): the v1.1 final-site events PLUS trace-site events at the FIRST
    qualified mention of each module attribute in the REASONING (prose or draft code: `re.fullmatch`, `np.argmax`), the clinical
    definition's site (a code's first mention): P2 at every trie-divergent token of the dot-prefixed attribute, P2C against every
    attribute of the same module mentioned EARLIER in the reasoning (no rejection condition, as clinically), at the first differing
    token. Modules and aliases come from the final code's imports. Same tokenization check as the final site. r1: the revised
    first-mention rules above (`ctx` must carry `prompt_lines` and `kinds`: bigcodebench_tci_r1's load_inventory / example_context)."""
    events, summ = extract_events(trace, tok, ctx, gold, seed=seed, example_id=example_id, n_null=n_null)
    inv = ctx if ctx is not None else ApiInventory({}, tok)
    if inv.tok is None:
        inv.tok = tok
    if r1 and (getattr(inv, "prompt_lines", None) is None or getattr(inv, "kinds", None) is None):
        raise ValueError("bigcodebench_tci_r1 needs the example's prompt lines and the api_kinds inventory (load_inventory / example_context)")
    span = final_code_span(trace)
    n_p2 = n_p2c = n_bad = 0
    n_copy = n_nonapi = n_kind_unknown = 0
    if span:
        code = trace[span[0]:span[1]]
        mods, names = import_maps(code, inv)
        r_end, _ = split_trace(trace)
        reasoning = trace[:r_end]
        ids, offsets = encode_with_offsets(tok, trace)
        copied = []
        if r1:
            pos = 0
            for line in reasoning.splitlines(keepends=True):
                if line.strip() in inv.prompt_lines:
                    copied.append((pos, pos + len(line)))
                pos += len(line)
        occ = []
        for mod in sorted(set(mods.values())):
            heads = alias_forms(mod, mods)
            for m in re.finditer(rf"(?<![\w.])(?:{'|'.join(re.escape(h) for h in heads)})(\.{_ID})\b", reasoning):
                attr = m.group(1)[1:]
                if inv.has_attr(mod, attr) and not inv.is_submodule(mod, attr):
                    if r1:
                        if any(a <= m.start(1) < b for a, b in copied):
                            n_copy += 1; continue
                        kind = inv.kinds.get(mod, {}).get(attr)
                        if kind in _NONAPI_KINDS:
                            n_nonapi += 1; continue
                        n_kind_unknown += kind is None or kind == "error"
                    occ.append((m.start(1), m.end(1), mod, attr))
        occ.sort()
        first, earlier = set(), defaultdict(list)                 # mod -> attrs mentioned so far (in order)
        mi = 0
        for dot, a_end, mod, attr in occ:
            if (mod, attr) in first:
                continue
            first.add((mod, attr))
            t_ids, t_offs, nxt = inv.trie(mod)
            ref = t_ids.get(attr)
            toks = [i for i, (a, b) in enumerate(offsets) if a < a_end and b > dot]
            ok = bool(toks) and ref is not None and offsets[toks[0]][0] == dot and offsets[toks[-1]][1] == a_end and [ids[i] for i in toks] == ref
            if not ok or toks[0] == 0:
                n_bad += 1; earlier[mod].append(attr); continue
            name = f"{mod}.{attr}"
            for k in range(len(ref)):
                comp = sorted(t for t, owners in nxt.get(tuple(ref[:k]), {}).items() if t != ref[k] and (owners - {attr}))
                if comp:
                    events.append(Event("P2", toks[k] - 1, ref[k], comp, name, mi, t_offs[attr][k], attr[:t_offs[attr][k]], False, bool(earlier[mod]),
                                        tokenization_ok=True, site="trace")); n_p2 += 1
            for y in earlier[mod]:
                ref_y = t_ids.get(y)
                if not ref_y or y == attr:
                    continue
                kd = next((k for k in range(min(len(ref), len(ref_y))) if ref[k] != ref_y[k]), None)
                if kd is None:
                    continue
                events.append(Event("P2C", toks[kd] - 1, ref[kd], [ref_y[kd]], name, mi, t_offs[attr][kd], attr[:t_offs[attr][kd]], False, True,
                                    sibling=f"{mod}.{y}", repeat=False, tokenization_ok=True, site="trace")); n_p2c += 1
            earlier[mod].append(attr); mi += 1
    events.sort(key=lambda e: (-e.q, e.kind))
    summ.update({"adapter": "v1.1+trace+r1" if r1 else "v1.1+trace", "P2_trace": n_p2, "P2C_trace": n_p2c, "trace_bad_tokenization": n_bad,
                 "P2": sum(1 for e in events if e.kind == "P2"), "P2C": sum(1 for e in events if e.kind == "P2C")})
    if r1:
        summ.update({"r1_prompt_copy_mentions": n_copy, "r1_nonapi_mentions": n_nonapi, "r1_kind_unknown_mentions": n_kind_unknown})
    return events, summ


class _BCBt(_BCB):
    spec = TaskSpec(name="bigcodebench_t", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                    phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                    validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")
    extract_events = staticmethod(extract_events_trace_site)


TASK_T = _BCBt()


class _BCBtci(_BCBt):
    """`bigcodebench_t`'s events (final + trace sites) with `bigcodebench_ci`'s clinical donor rule (P2 <-> P2C), for the causal
    assay AT THE TRACE SITE (rank with read_attribution --contrast --site trace, knock in with knockin_bins --site trace, which
    also takes donors from that site only): the screen's additional test of the recommended programming design, 2026-10-27."""
    spec = TaskSpec(name="bigcodebench_tci", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                    phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                    validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")
    donor_compatible = staticmethod(_BCBci.donor_compatible)


TASK_TCI = _BCBtci()


class _BCBtci_r1(_BCBtci):
    """`bigcodebench_tci` with the r1 first-mention rules (above): the batch directory must hold `api_kinds.json` (the attribute kinds,
    scripts/dt005/bcb/api_kinds.py, from the evaluation image) beside `api_inventory.json`, and `<example_id>/prompt.txt`. Same donor
    rule and final-site events as bigcodebench_tci, which stays unchanged (its outputs are read with it)."""
    spec = TaskSpec(name="bigcodebench_tci_r1", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                    phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="pass_at_1",
                    validity_key="answer_valid_rate", locus_suffix=None, gold_kind="tests")

    @staticmethod
    def extract_events(trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL):
        return extract_events_trace_site(trace, tok, ctx, gold, seed=seed, example_id=example_id, n_null=n_null, r1=True)

    @staticmethod
    def load_inventory(data_dir, tok, mode="char", inventory_path=None):
        p = Path(inventory_path) if inventory_path else Path(data_dir) / "api_inventory.json"
        inv = ApiInventory.from_file(p, tok)
        inv.kinds = json.loads((p.parent / "api_kinds.json").read_text())["kinds"]
        inv.data_dir = Path(data_dir)
        return inv

    @staticmethod
    def example_context(inv, example_id):
        ctx = copy.copy(inv)                                          # shares the modules and the trie cache
        ctx.prompt_lines = prompt_lines((inv.data_dir / example_id / "prompt.txt").read_text())
        return ctx


TASK_TCI_R1 = _BCBtci_r1()
