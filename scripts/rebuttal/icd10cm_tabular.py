#!/usr/bin/env python3
"""ICD-10-CM tabular (the CDC/NCHS `icd10cm-tabular-<FY>.xml`, public reference data): codes, descriptions, the
hierarchy and the official *Excludes1* relations ("NOT CODED HERE": the two conditions cannot occur together).
DT-003 A1 uses it as the generator's exclusivity source for B (memo A1 §1.1a item 5, 2026-10-16): the partners of a
code A are the concrete codes that an Excludes1 note on A or on one of A's ancestors names (directly, as a prefix
`E10.-`, or as a range `I21.0-I21.4`), plus, in the other direction, the codes under a node whose Excludes1 note
names A or an ancestor of A. A's own subtree is never a partner. Order is deterministic: partners named by A's own
note first, then by the nearest ancestor's note, then reverse matches; within a source, same specificity as A first
(|len(B) - len(A)|), then the code string.

    from icd10cm_tabular import Tabular
    t = Tabular("data/icd10cm/icd10cm-tabular-2026.xml"); t.partners("E11.9")[:3]; t.desc("E10.9")

Seventh characters: a code like `S42.111A` is looked up at its stem `S42.111`; a partner under a node that defines
7th characters (`sevenChrDef` on it or an ancestor) gets A's 7th character appended.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict

CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)(\.?-)?(?:\s*-\s*([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?))?")


class Tabular:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.desc_of, self.parent, self.children, self.excl1, self.seven = {}, {}, defaultdict(list), defaultdict(list), set()
        for ch in root.iter("chapter"):
            for sec in ch.iter("section"):
                for d in sec.findall("diag"):
                    self._walk(d, None)
        # reverse index: category prefix of every token in every Excludes1 note -> owner codes
        self.rev = defaultdict(set)
        for owner, notes in self.excl1.items():
            for n in notes:
                for m in CODE_RE.finditer(n):
                    self.rev[m.group(1)[:3]].add(owner)

    def _walk(self, d, parent):
        name = (d.findtext("name") or "").strip()
        if name:
            self.desc_of[name] = (d.findtext("desc") or "").strip()
            self.parent[name] = parent
            if parent:
                self.children[parent].append(name)
            for ex in d.findall("excludes1"):
                for n in ex.findall("note"):
                    self.excl1[name].append((n.text or "").strip())
            if d.find("sevenChrDef") is not None:
                self.seven.add(name)
        for c in d.findall("diag"):
            self._walk(c, name or parent)

    # ---- hierarchy helpers
    def stem(self, code):
        """The tabular node for a code: itself, or its stem without a 7th character."""
        if code in self.desc_of:
            return code, ""
        if len(code) >= 8 and code[:-1] in self.desc_of:
            return code[:-1], code[-1]
        if len(code) >= 8 and code[:-1].rstrip("X") in self.desc_of:      # placeholder X before the 7th character
            return code[:-1].rstrip("X"), code[-1]
        return None, ""

    def ancestors(self, node):
        out = []
        while node:
            out.append(node)
            node = self.parent.get(node)
        return out

    def leaves(self, node):
        if node not in self.children or not self.children[node]:
            return [node]
        out = []
        for c in self.children[node]:
            out += self.leaves(c)
        return out

    def desc(self, code):
        node, _ = self.stem(code)
        return self.desc_of.get(node, "") if node else ""

    def needs_seventh(self, node):
        return any(a in self.seven for a in self.ancestors(node))

    # ---- Excludes1
    def _expand(self, c1, dash, c2):
        """Concrete leaf codes named by one token of an Excludes1 note."""
        if c2:                                   # range within one category
            cat = c1[:3]
            lo, hi = c1, c2
            return [x for x in self.leaves(cat) if cat == x[:3] and lo <= x <= hi] if cat in self.desc_of else []
        base = c1.rstrip(".")
        if base in self.desc_of:
            return self.leaves(base)
        return []

    def partners(self, code, max_reverse=200):
        node, seventh = self.stem(code)
        if node is None:
            return []
        own = set(self.ancestors(node)) | set(self.leaves(node))
        rank = {}                                            # partner -> (source rank: 0 own note, k = k-th ancestor, 100 reverse)
        for depth, a in enumerate(self.ancestors(node)):     # forward: notes on A or its ancestors
            for n in self.excl1.get(a, ()):
                for m in CODE_RE.finditer(n):
                    for b in self._expand(m.group(1), m.group(2), m.group(3)):
                        rank.setdefault(b, depth)
        for owner in self.rev.get(node[:3], ()):             # reverse: notes elsewhere that name A or an ancestor
            if owner in own:
                continue
            for n in self.excl1.get(owner, ()):
                for m in CODE_RE.finditer(n):
                    named = set(self._expand(m.group(1), m.group(2), m.group(3)))
                    if named & own:
                        for b in self.leaves(owner)[:max_reverse]:
                            rank.setdefault(b, 100)
        for b in own:
            rank.pop(b, None)
        # tie-break within a source and specificity: the partner whose description shares the most words with A's (qualifiers such as
        # "unspecified" / "without complications" and content words such as "nephropathy") comes first (22:10 ET Oct 16: the trial
        # pair K51.90 "unspecified" -> K50.00 "small intestine" should have been K50.90 "unspecified"; E11.21 -> E08.21, not E08.00)
        aw = self._desc_words(self.desc_of.get(node, ""))
        shared = lambda b: len(aw & self._desc_words(self.desc_of.get(b, "")))
        out = []
        for b in sorted(rank, key=lambda x: (rank[x], abs(len(x) - len(node)), -shared(x), x)):
            out.append(b + seventh if (seventh and self.needs_seventh(b)) else b)
        return out

    _STOP = {"of", "the", "and", "or", "with", "without", "in", "to", "not", "due", "other", "specified", "unspecified", "disease",
             "disorder", "syndrome", "type", "site"}
    QUALIFIERS = {"unspecified", "specified", "without", "with", "complications", "complication", "acute", "chronic", "right", "left",
                  "bilateral", "unilateral", "initial", "subsequent", "sequela", "mild", "moderate", "severe", "recurrent", "remission",
                  "small", "large", "intestine", "unspecified,"}

    @classmethod
    def _desc_words(cls, desc):
        """The description's words minus a small stoplist, lower-cased (qualifiers kept)."""
        return {w.strip(",;()").lower() for w in desc.split() if w.strip(",;()").lower() not in cls._STOP or w.strip(",;()").lower() in cls.QUALIFIERS}

    def related(self, a, b):
        return b in self.partners(a) or a in self.partners(b)


if __name__ == "__main__":
    import sys
    t = Tabular(sys.argv[1])
    for c in sys.argv[2:]:
        ps = t.partners(c)
        print(f"{c} ({t.desc(c)}): {len(ps)} Excludes1 partners; first: {[(p, t.desc(p)[:40]) for p in ps[:5]]}")
