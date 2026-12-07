"""Two toy tokenizers that stand in for the real pair in CPU tests.

The property every tokenizer-invariant quantity in DT-001 has to satisfy is that the teacher
and a cross-family student, tokenising the same text differently, still produce the same
distribution over span buckets and pair their events at the same characters. `CharTok` is
Qwen-like on codes (one token per character, the leading space merged into the letter);
`DigitTok` is SmolLM3/Llama-like (runs of digits merge into one token, so 'N18.9' becomes
'N' '18' '.' '9' and some per-character decisions do not exist at all).
"""


class Enc:
    def __init__(self, ids, offsets):
        self.ids, self.offsets = ids, offsets


class CharTok:
    """One token per character, except ' X' (space + capital) merges -- Qwen-like on codes."""

    def encode(self, text, add_special_tokens=False):
        ids, offs, i = [], [], 0
        while i < len(text):
            if text[i] == " " and i + 1 < len(text) and text[i + 1].isupper():
                ids.append(1000 + ord(text[i + 1])); offs.append((i, i + 2)); i += 2
            else:
                ids.append(ord(text[i])); offs.append((i, i + 1)); i += 1
        return Enc(ids, offs)


class DigitTok(CharTok):
    """CharTok, but runs of digits merge into one token -- SmolLM3 / Llama-like."""

    def encode(self, text, add_special_tokens=False):
        e = super().encode(text)
        ids, offs, i = [], [], 0
        while i < len(e.ids):
            a, b = e.offsets[i]
            if text[a:b].isdigit():
                j = i
                while j + 1 < len(e.ids) and text[e.offsets[j + 1][0]:e.offsets[j + 1][1]].isdigit():
                    j += 1
                ids.append(5000 + int(text[a:e.offsets[j][1]])); offs.append((a, e.offsets[j][1])); i = j + 1
            else:
                ids.append(e.ids[i]); offs.append(e.offsets[i]); i += 1
        return Enc(ids, offs)
