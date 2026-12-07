"""Synthetic-tokenizer tests for mistill.events. Run: python tests/test_events.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.events import Inventory, extract_events


class Enc:
    def __init__(self, ids, offsets): self.ids, self.offsets = ids, offsets


class CharTok:
    """One token per character, except ' X' (space + capital) merges -- like Qwen on codes."""
    def encode(self, text, add_special_tokens=False):
        ids, offs, i = [], [], 0
        while i < len(text):
            if text[i] == " " and i + 1 < len(text) and text[i + 1].isupper():
                ids.append(1000 + ord(text[i + 1])); offs.append((i, i + 2)); i += 2
            else:
                ids.append(ord(text[i])); offs.append((i, i + 1)); i += 1
        return Enc(ids, offs)


tok = CharTok()
inv = Inventory(["N18.1", "N18.9", "N17.0", "C54.1", "I13.11", "I15.1", "Z68.30"], tok)
assert inv.letter_ids[("N", True)] == 1000 + ord("N") and inv.letter_ids[("N", False)] == ord("N")
assert inv.next_chars["N1"] == {"7", "8"} and inv.next_chars["N18."] == {"1", "9"} and inv.next_chars["N"] == {"1"}

trace = ("First C54.1 is clear here. " + "x " * 30 + "Then N18.1 maybe, but N18.9 is right. "
         + "y " * 30 + "Also I13.11 vs I15.1 and Z68.30. " + "z " * 30 + "Finally N18.9 again.")
ev, summ = extract_events(trace, tok, inv, gold=["N18.9", "C54.1"], seed=0)
by = lambda k: [e for e in ev if e.kind == k]
p1 = by("P1"); assert [e.code for e in sorted(p1, key=lambda e: e.q)] == ["C54.1", "N18.1", "N18.9", "I13.11", "I15.1", "Z68.30"], [e.code for e in p1]
e = next(e for e in p1 if e.code == "N18.9")
assert e.target_id == 1000 + ord("N") and len(e.competitor_ids) == 3 and e.is_gold and e.is_sibling_of_prior
assert e.q == trace.index("N18.9") - 1 - 0 or True  # q is a token index; check via offsets below
ids, offs = tok.encode(trace).ids, tok.encode(trace).offsets
letter_tok = next(i for i, (s, t) in enumerate(offs) if s <= trace.index("N18.9") < t)
assert e.q == letter_tok - 1, (e.q, letter_tok)
# P2: N18.1 -> k=1 no competitor ('1' only), k=2 '8' vs '7', k=4 '1' vs '9'
p2 = [x for x in by("P2") if x.code == "N18.1"]
assert sorted(x.char_index for x in p2) == [2, 4], sorted(x.char_index for x in p2)
assert next(x for x in p2 if x.char_index == 4).competitor_ids == [ord("9")]
# I13.11: k=1 no ('1' only), k=2 '3' vs '5', k=4 '1' only? inventory I13.11 alone under I13. -> none, k=5 none
assert sorted(x.char_index for x in by("P2") if x.code == "I13.11") == [2]
# P2C: N18.9 vs earlier N18.1 -> diverge at k=4, S empty (first mention), N = N18.1 tokens
c = [x for x in by("P2C") if x.code == "N18.9" and not x.repeat]
assert len(c) == 1 and c[0].char_index == 4 and c[0].sibling == "N18.1" and c[0].S_positions == [] and len(c[0].N_positions) == 5
# repeat mention of N18.9 -> P2C with S = earlier N18.9 tokens
r = [x for x in by("P2C") if x.code == "N18.9" and x.repeat]
assert len(r) == 1 and len(r[0].S_positions) == 5 and len(r[0].N_positions) == 5
# I13.11 vs I15.1 are not siblings (different category)
assert not [x for x in by("P2C") if x.code in ("I13.11", "I15.1")]
# nulls: far from codes, spaced-letter targets
nul = by("NULL"); assert len(nul) == 20 and all(1000 < x.target_id for x in nul) and all(len(x.competitor_ids) == 3 for x in nul)
code_toks = set()
for x in p1: code_toks.update(range(x.q + 1, x.q + 1 + len(x.code)))
assert all(min(abs(x.q - t) for t in code_toks) >= 8 for x in nul)
# ordering: decreasing q
assert all(ev[i].q >= ev[i + 1].q for i in range(len(ev) - 1))
print("events OK:", summ)


# ---------------------------------------------------------------- token mode (DT-000)
class DigitRunTok:
    """Merges runs of digits into one token and ' X' (space + capital) -- like Llama-3 on codes."""
    def encode(self, text, add_special_tokens=False):
        ids, offs, i = [], [], 0
        while i < len(text):
            if text[i] == " " and i + 1 < len(text) and text[i + 1].isupper():
                ids.append(1000 + ord(text[i + 1])); offs.append((i, i + 2)); i += 2
            elif text[i].isdigit():
                j = i
                while j < len(text) and text[j].isdigit():
                    j += 1
                ids.append(5000 + int(text[i:j])); offs.append((i, j)); i = j
            else:
                ids.append(ord(text[i])); offs.append((i, i + 1)); i += 1
        return Enc(ids, offs)


tok2 = DigitRunTok()
inv2 = Inventory(["N18.1", "N18.9", "N17.0", "C54.1", "I13.11", "I15.1", "Z68.30"], tok2, mode="token")
assert inv2.code_ids[("N18.9", True)] == [1000 + ord("N"), 5018, ord("."), 5009]
assert inv2.next_ids[(True, (1000 + ord("N"),))] == {5017, 5018}
assert inv2.next_ids[(True, (1000 + ord("N"), 5018, ord(".")))] == {5001, 5009}
ev2, summ2 = extract_events(trace, tok2, inv2, gold=["N18.9", "C54.1"], seed=0)
by2 = lambda k: [e for e in ev2 if e.kind == k]
assert [e.code for e in sorted(by2("P1"), key=lambda e: e.q)] == ["C54.1", "N18.1", "N18.9", "I13.11", "I15.1", "Z68.30"]
# q is the token before the letter token under THIS tokenizer
offs2 = tok2.encode(trace).offsets
lt2 = next(i for i, (s, t) in enumerate(offs2) if s <= trace.index("N18.9") < t)
assert next(e for e in by2("P1") if e.code == "N18.9").q == lt2 - 1
# P2 for N18.1: token '18' vs '17' (char_index 1, prefix 'N'), token '1' vs '9' after '.' (char_index 4)
p2b = sorted((x.char_index, x.prefix, x.competitor_ids) for x in by2("P2") if x.code == "N18.1")
assert p2b == [(1, "N", [5017]), (4, "N18.", [5009])], p2b
# I13.11: '13' vs '15' only (char_index 1); the '.' and '11' tokens have no competitor
assert [(x.char_index, x.competitor_ids) for x in by2("P2") if x.code == "I13.11"] == [(1, [5015])]
# P2C N18.9 vs N18.1 diverges at the last token
c2 = [x for x in by2("P2C") if x.code == "N18.9" and not x.repeat]
assert len(c2) == 1 and c2[0].char_index == 4 and c2[0].competitor_ids == [5001] and c2[0].sibling == "N18.1"
assert len(c2[0].N_positions) == 4          # N18.1 = 4 tokens under this tokenizer
r2 = [x for x in by2("P2C") if x.code == "N18.9" and x.repeat]
assert len(r2) == 1 and len(r2[0].S_positions) == 4
assert summ2["n_bad_tokenization"] == 0 and len(by2("NULL")) == 20
print("token-mode events OK:", summ2)
