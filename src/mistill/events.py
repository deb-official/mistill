"""Decision events in a trace, defined at the token level (HD-001).

Qwen3 tokenises an ICD-10-CM code as one letter token followed by one token per character:
' N' '1' '8' '.' '9'. That makes the two phases the paper argues for mechanical:

    P1   the chapter letter -- which REGION of the label space. Decided at the position
         whose output is the letter; contrast = the other chapter letters in the inventory.
    P2   each subsequent character -- which category / subcode WITHIN the prefix so far.
         Contrast = characters that continue the prefix to some other inventory code.
    P2C  the P2 event at the character where the code diverges from a sibling (same
         3-character category) that the trace named EARLIER -- the paper's near-miss.
         Also carries the token positions of earlier mentions of the code (shortlist, S)
         and of the sibling (near-miss, N) for the QK loop-back score.
    NULL prose positions far from any code, scored with a random letter as target --
         the calibration set for whatever selection procedure is applied downstream.

Every event is a position q (the INPUT token whose OUTPUT is the decision), a target token
id, and competitor token ids. Nothing here touches the model; the scoring script adds the
prompt offset and evaluates margins. Positions are trace-relative token indices.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field, asdict

CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")
N_NULL = 20
NULL_GAP = 8            # tokens between a null position and the nearest code token
CATEGORY_LEN = 3


def encode_with_offsets(tok, text):
    """(ids, offsets) from either a `tokenizers.Tokenizer` or an HF fast tokenizer."""
    if hasattr(tok, "encode") and not hasattr(tok, "__call__"):
        enc = tok.encode(text, add_special_tokens=False)
        return list(enc.ids), [tuple(o) for o in enc.offsets]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def single_id(tok, s):
    """Token id of `s` if it is exactly one token, else None."""
    ids, _ = encode_with_offsets(tok, s)
    return ids[0] if len(ids) == 1 else None


@dataclass
class Event:
    kind: str                      # P1 | P2 | P2C | NULL
    q: int                         # trace-relative index of the input token whose output is the decision
    target_id: int
    competitor_ids: list
    code: str = ""
    mention_index: int = -1        # ordinal among first mentions, -1 for NULL
    char_index: int = 0            # which character of the code (0 = letter)
    prefix: str = ""
    is_gold: bool = False
    is_sibling_of_prior: bool = False
    sibling: str = ""
    repeat: bool = False           # P2C on a repeat occurrence (S non-empty)
    S_positions: list = field(default_factory=list)
    N_positions: list = field(default_factory=list)
    tokenization_ok: bool = True
    site: str = ""                 # QA tasks (DT-004): 'final' = the final answer line (primary), 'trace' = a reasoning mention (secondary); ICD: ''


class Inventory:
    """Prefix trie over the inventory codes plus the letter-token table.

    mode="char" (HD-001, Qwen3): one token per character after the letter; the trie is over
    characters and every event is a single-character decision.
    mode="token" (cross-family students, DT-000): the trie is over each code's OWN token ids
    under this tokenizer, per spacing variant, so a tokenizer that merges digit runs ("18")
    yields chunk-level decisions instead. The letter must still be one token (P1).
    """

    def __init__(self, codes, tok, mode="char"):
        self.codes = sorted(set(codes))
        self.mode = mode
        self.next_chars = defaultdict(set)          # prefix -> chars that continue it
        for c in self.codes:
            for k in range(len(c)):
                self.next_chars[c[:k]].add(c[k])
        letters = sorted({c[0] for c in self.codes})
        self.letter_ids = {}                         # (letter, spaced) -> id
        for L in letters:
            for spaced in (True, False):
                i = single_id(tok, (" " if spaced else "") + L)
                if i is not None:
                    self.letter_ids[(L, spaced)] = i
        self.char_ids = {}
        for ch in sorted({ch for c in self.codes for ch in c}):
            self.char_ids[ch] = single_id(tok, ch)
        if mode == "token":
            self.code_ids = {}                       # (code, spaced) -> token ids of pre+code
            self.code_offsets = {}                   # (code, spaced) -> char offset of each token within the code
            self.next_ids = defaultdict(set)         # (spaced, prefix ids) -> ids that continue it
            for c in self.codes:
                for spaced in (True, False):
                    pre = " " if spaced else ""
                    ids, offs = encode_with_offsets(tok, pre + c)
                    if not ids or offs[-1][1] != len(pre) + len(c):
                        continue
                    self.code_ids[(c, spaced)] = ids
                    self.code_offsets[(c, spaced)] = [max(a - len(pre), 0) for a, _ in offs]
                    for k in range(1, len(ids)):
                        self.next_ids[(spaced, tuple(ids[:k]))].add(ids[k])

    def token_contrast(self, spaced, prefix_ids, tid):
        others = sorted(self.next_ids.get((spaced, tuple(prefix_ids)), set()) - {tid})
        return tid, others

    def letter_contrast(self, letter, spaced):
        tid = self.letter_ids.get((letter, spaced))
        comp = [i for (L, sp), i in self.letter_ids.items() if sp == spaced and L != letter]
        return tid, comp

    def char_contrast(self, prefix, ch):
        others = sorted(self.next_chars.get(prefix, set()) - {ch})
        comp = [self.char_ids[o] for o in others if self.char_ids.get(o) is not None]
        return self.char_ids.get(ch), comp


def _token_at_char(offsets, ch, lo=0):
    """Index of the token whose span covers character `ch`, searching from token `lo`."""
    for i in range(lo, len(offsets)):
        s, e = offsets[i]
        if s <= ch < e:
            return i
        if s > ch:
            break
    return None


MAX_P2C_PER_PAIR = 2    # first mention (OV only) + first repeat with a shortlist (loop-back)


def extract_events(trace, tok, inventory: Inventory, gold, seed=0, n_null=N_NULL):
    """All decision events of one trace. Returns (events, summary).

    P2C events are capped per (code, sibling) pair: the first mention (no earlier mention of
    the code, so OV attribution only) and the first later occurrence that has one (the
    loop-back score needs S). Uncapped, repeat mentions produced 9,474 P2C events over 100
    traces with one note at 1,098 -- copies of the same contrast, not new decisions.
    """
    ids, offsets = encode_with_offsets(tok, trace)
    gold = set(gold)
    in_inv = set(inventory.codes)
    occ = []                                          # (char_start, code) for every occurrence
    for mt in CODE_RE.finditer(trace):
        if mt.group(1) in in_inv:
            occ.append((mt.start(), mt.group(1)))
    events, code_tokens = [], set()
    first_idx, seen_cat, earlier_occ = {}, {}, defaultdict(list)   # code -> [token lists]
    p2c_count = defaultdict(int)                      # (code, sibling) -> events emitted
    n_bad = 0
    token_mode = getattr(inventory, "mode", "char") == "token"
    for start, code in occ:
        if token_mode:
            # the tokens overlapping the code span; in context they must equal the code's
            # standalone tokenisation for the token trie to apply
            end = start + len(code)
            toks = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
            spaced = bool(toks) and offsets[toks[0]][0] < start
            ref = inventory.code_ids.get((code, spaced))
            ok = bool(toks) and ref is not None and [ids[i] for i in toks] == ref and offsets[toks[-1]][1] == end
            tok_char = inventory.code_offsets.get((code, spaced), [])
        else:
            # token index per character; the letter token may also cover the leading space
            toks = []
            lo = 0
            for k in range(len(code)):
                ti = _token_at_char(offsets, start + k, lo)
                toks.append(ti)
                if ti is not None:
                    lo = ti
            ok = all(t is not None for t in toks) and len(set(toks)) == len(toks) \
                and all(offsets[toks[k]][1] - max(offsets[toks[k]][0], start) == 1 for k in range(1, len(code)))
        code_tokens.update(t for t in toks if t is not None)
        is_first = code not in first_idx
        cat = code[:CATEGORY_LEN]
        if is_first:
            mi = len(first_idx)
            first_idx[code] = mi
            sib_prior = cat in seen_cat and any(s != code for s in seen_cat[cat])
            if not ok or toks[0] is None or toks[0] == 0:
                n_bad += 1
            elif token_mode:
                tid, comp = inventory.letter_contrast(code[0], spaced)
                if tid is not None and comp:
                    events.append(Event("P1", toks[0] - 1, tid, comp, code, mi, 0, "",
                                        code in gold, sib_prior, tokenization_ok=ok))
                for k in range(1, len(toks)):
                    tid, comp = inventory.token_contrast(spaced, ref[:k], ref[k])
                    if not comp:
                        continue
                    ci = tok_char[k]
                    events.append(Event("P2", toks[k] - 1, tid, comp, code, mi, ci, code[:ci],
                                        code in gold, sib_prior, tokenization_ok=ok))
            else:
                spaced = offsets[toks[0]][0] < start
                tid, comp = inventory.letter_contrast(code[0], spaced)
                if tid is not None and comp:
                    events.append(Event("P1", toks[0] - 1, tid, comp, code, mi, 0, "",
                                        code in gold, sib_prior, tokenization_ok=ok))
                for k in range(1, len(code)):
                    if not code[k].isalnum():
                        continue
                    tid, comp = inventory.char_contrast(code[:k], code[k])
                    if tid is None or not comp:
                        continue
                    events.append(Event("P2", toks[k] - 1, tid, comp, code, mi, k, code[:k],
                                        code in gold, sib_prior, tokenization_ok=ok))
        # contrastive: a sibling of the same category was named earlier
        sibs = [s for s in seen_cat.get(cat, []) if s != code]
        if sibs and ok:
            for s in sibs:
                if token_mode:
                    sref = inventory.code_ids.get((s, spaced))
                    kd = next((k for k in range(min(len(ref), len(sref or []))) if ref[k] != sref[k]), None)
                    if kd is None:
                        continue
                    tid, cid = ref[kd], sref[kd]
                    kchar = tok_char[kd]
                else:
                    kd = next((k for k in range(min(len(code), len(s))) if code[k] != s[k]), None)
                    if kd is None or kd >= len(toks) or not code[kd].isalnum():
                        continue
                    tid = inventory.char_ids.get(code[kd]); cid = inventory.char_ids.get(s[kd])
                    if tid is None or cid is None:
                        continue
                    kchar = kd
                S = [t for lst in earlier_occ[code] for t in lst]
                N = [t for lst in earlier_occ[s] for t in lst]
                if p2c_count[(code, s)] >= MAX_P2C_PER_PAIR or (not is_first and not S):
                    continue
                p2c_count[(code, s)] += 1
                events.append(Event("P2C", toks[kd] - 1, tid, [cid], code, first_idx[code], kchar,
                                    code[:kchar], code in gold, True, sibling=s,
                                    repeat=not is_first, S_positions=S, N_positions=N,
                                    tokenization_ok=ok))
        seen_cat.setdefault(cat, [])
        if code not in seen_cat[cat]:
            seen_cat[cat].append(code)
        earlier_occ[code].append([t for t in toks if t is not None])
    # null events: prose positions at least NULL_GAP tokens from any code token
    rng = random.Random(seed)
    near = set()
    for t in code_tokens:
        near.update(range(t - NULL_GAP, t + NULL_GAP + 1))
    cand = [i for i in range(1, len(ids) - 1) if i not in near]
    rng.shuffle(cand)
    spaced_letters = sorted(L for (L, sp) in inventory.letter_ids if sp)
    for q in sorted(cand[:n_null]):
        L = rng.choice(spaced_letters)
        tid, comp = inventory.letter_contrast(L, True)
        events.append(Event("NULL", q, tid, comp))
    events.sort(key=lambda e: (-e.q, e.kind))
    summary = {"n_tokens": len(ids), "n_occurrences": len(occ), "n_first_mentions": len(first_idx),
               "n_bad_tokenization": n_bad,
               **{k: sum(1 for e in events if e.kind == k) for k in ("P1", "P2", "P2C", "NULL")},
               "n_P2C_with_S": sum(1 for e in events if e.kind == "P2C" and e.S_positions)}
    return events, summary


def events_to_records(events):
    return [asdict(e) for e in events]
