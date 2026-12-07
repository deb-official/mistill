"""MuSiQue-Ans as a registry task (DT-004 B2; the one-page specification is PLAN/DT-004-ADAPTER-SPEC.md, v1, PROVISIONAL).

Prompt: titled, numbered passages, the question, an instruction fixing the final-answer line. Candidates: a label-free
answer-role set from the passages (titles, dates, quantities, capitalised phrases; `cand-v1`, stored at render time) plus the
phrases the trace names after an answer cue (trace-role candidates, derived per trace). Events: the ICD token-trie rule over
candidate strings -- P2 at the first mention of a decision candidate at every trie-divergent token, P2C against an earlier
trace-role alternative at the first differing token, NULL positions for calibration. Regions reuse the existing per-event
bucket names (`self_line` = the answer-mention region, `sibling_lines` = the alternative-mention region, S / N / prefix) so
mech.event_token_buckets is untouched. No P1, no locus. Parser: the last `Answer:` line after `</think>`. Scorer: the official
EM / F1 semantics (mistill.metrics.qa_em_f1). Public data: text may be printed."""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from .. import mech as M
from ..buckets import Bucket, _sentences
from ..events import Event, MAX_P2C_PER_PAIR, N_NULL, NULL_GAP, encode_with_offsets
from ..metrics import qa_em, qa_em_f1, qa_normalize
from .base import TaskSpec

SPEC = TaskSpec(name="musique", event_kinds=("P2", "P2C"), pool_kinds=("P2", "P2C"), loss_phases=("P2",), has_locus=False,
                phase_of={"P2": "P2", "P2C": "P2"}, pool_of={"P2": "P2", "P2C": "P2C"}, primary_metric_key="answer_f1",
                validity_key="answer_valid_rate", locus_suffix=None, gold_kind="answer")

HEADER = "PASSAGES\n\n"
QMARK = "QUESTION\n"
INSTRUCTIONS_BY_VERSION = {
    "v1": ("INSTRUCTIONS\nUse only the passages above. Reason step by step, then give the final answer on its own last "
           "line in the form:\nAnswer: <short answer>"),                                   # the 2026-10-23 smoke10 (history)
    "v2": ("INSTRUCTIONS\nUse only the passages above. After your reasoning, write exactly one final line: `Answer: <short answer>`. "
           "Give only the requested name, entity, date, number, or brief phrase. Do not include an explanatory sentence on that line."),
}
PROMPT_VERSION = "v2"
INSTRUCTION = INSTRUCTIONS_BY_VERSION[PROMPT_VERSION]
PASSAGE_WINDOW = 32          # words per passage bucket (the note-window convention)
CAND_VERSION = "cand-v1"
MAX_ANSWER_WORDS = 30
MAX_E_CANDIDATES = 400
_PASS_RE = re.compile(r"^\[(\d+)\] Title: (.*)$", re.M)
_ANS_RE = re.compile(r"^[ \t]*(?:\*\*)?[ \t]*answer[ \t]*:(?:\*\*)?[ \t]*(.+?)[ \t]*(?:\*\*)?[ \t]*$", re.I | re.M)
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_DATE_RE = re.compile(r"\b(?:\d{1,2}\s+)?(?:" + _MONTHS + r")(?:\s+\d{1,2})?(?:,?\s+\d{4})?\b")
_QTY_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent|km|kilomet(?:re|er)s?|miles?|mi|met(?:re|er)s?|km2|ft|feet|kg|tons?|tonnes?|"
                     r"people|inhabitants|residents|years?|million|billion|thousand|hectares|acres|seats|votes|points|goals|episodes|"
                     r"seasons|members|students|minutes|hours|days|months)\b", re.I)
_CONNECT = r"(?:of|the|and|de|la|du|von|van|da|del|y|di|le|des|&|for|in|on)"
_CAP_RE = re.compile(r"\b[A-Z][\w'’\-]*(?:\s+(?:" + _CONNECT + r"|[A-Z][\w'’\-]*)){0,5}\b")
_STOP = {"the", "this", "that", "these", "those", "it", "its", "he", "she", "they", "we", "you", "i", "in", "on", "at", "by", "for",
         "with", "from", "as", "an", "a", "and", "but", "or", "if", "when", "while", "after", "before", "during", "since", "until",
         "however", "also", "then", "there", "here", "his", "her", "their", "our", "some", "many", "most", "both", "each", "other",
         "such", "one", "two", "three", "first", "second", "third", "later", "although", "because", "although", "according", "of",
         "to", "is", "was", "were", "are", "be", "been", "has", "have", "had", "not", "no", "yes", "so", "thus", "than", "into", "over",
         "under", "between", "among", "about", "through", "another", "new", "early", "late", "following", "born", "died"}
# v1.2 (2026-10-23, after the v2 smoke: one hedging trace named 16 "alternatives" through generic cues and produced 241 P2C events):
# only ANSWER-ANCHORED cues make a trace-role candidate; generic hedges ("could be", "might be", "is likely" ...) are counted as
# weak cues and never become candidates -- the user's note: cue expressions do not establish answer role on their own.
# v1.3: ONE verb list for every answer-anchored cue ("so the answer should be X" used to match the narrower "so the answer" branch and
# left "should be X" in the capture), the captured phrase stripped of leading hedges / articles and required to carry CONTENT
# (a digit or a capital letter, or a match of a passage candidate) -- "the period", "both", "that there", "based on the passages"
# are not alternatives.
_CUE_RE = re.compile(r"(?:final |so the |so,? the |the |my )?answer(?: here| to (?:the|this) question)?"
                     r"(?: is| was| would be| should be| could be| might be| must be| would then be| remains|:)\s*(?:\*\*|\"|“|')?\s*"
                     r"([^\n.;:!?*\"”']{1,80})", re.I)
_LEAD_HEDGE = re.compile(r"^(?:(?:probably|perhaps|likely|possibly|still|just|simply|indeed|clearly|therefore|then|that|also|either|only|"
                         r"most likely|more precisely|more specifically|based on (?:the )?(?:given )?passages?,?|according to (?:the )?passages?,?|"
                         r"the (?:one|name|period|date|year|answer|information|same)|a|an|the)\s+)+", re.I)
_WEAK_CUE_RE = re.compile(r"\b(?:is likely|could be|might be|would be|should be|must be|probably|perhaps|possibly)\s+(?:\*\*|\"|“|')?\s*([^\n.;:!?*\"”']{1,80})", re.I)
_ABSTAIN_RE = re.compile(r"\b(?:not (?:mentioned|provided|stated|given|specified|available)|no (?:information|answer|mention)|cannot (?:be )?determine|unknown|unanswerable|insufficient)\b", re.I)
_TRAIL_CONNECT = re.compile(r"(?:\s+(?:" + _CONNECT + r"))+$")
_CLAUSE_CUT = re.compile(r"\s*,(?!\d)|\s+(?:but|and|which|who|that|because|since|although|though|so|then|however|while|whereas|or|not|rather|instead|as|if|when|where|given|also known|aka)\b", re.I)
# v1.4 (2026-10-23, after the two AI drafts of the v1.3 event audit; PROVISIONAL until the Stage-4 lock):
#  * an ABSTAINING final answer ("No information provided.", "The passage does not specify ...") is a decision but not an answer
#    value: the trace contributes NO mechanism events (it is still scored behaviourally);
#  * a trace-role candidate keeps its conjunction when "and" is followed by a capitalised word or a number ("World War I
#    and World War II", "December and April", "Western Front in WWI and Normandy in WWII"), and leading "both / either / between /
#    from" are stripped -- the v1.3 cut produced "both World War I", "between December";
#  * a phrase opening with a wh-word (a restatement of the question) or a citation marker ("[7]", "passage 3") is not a candidate;
#  * SAME REFERENT, label-free: two candidates whose referent keys (lower case, punctuation / symbols / dashes as spaces, articles
#    and range / conjunction words dropped) are equal or one contains the other as a contiguous token run are the SAME answer
#    hypothesis ("Wilson" / "Woodrow Wilson", "1940-1944" / "1940–1944" / "1940 to 1944", "1620" / "September 6, 1620",
#    "1960s" / "mid-1960s", "World War I" / "World War I and World War II") -- no P2C between them. Under this convention a P2C
#    alternative must be MUTUALLY EXCLUSIVE with the answer; a one-war vs two-war revision is not counted. Token-SET containment
#    (function words of / in / at / on / for dropped) also counts: "church of Ss Leonard & Mary" / "Ss Leonard & Mary church";
#  * a trace-role candidate must open with a capital letter or a digit, or contain a digit ("mid-1960s"), and must not be a clause
#    (no finite / auxiliary verb, not "there ..."): "Wilson was the president during", "there was no king of Cameroon in 1306",
#    "looking for the child of Andrew Jackson", "president of Colombia", "based on WWI" are not candidates. Known cost: a lower-case
#    descriptive alternative ("the church in New Rochelle") is lost too; contraction fragments ("Cameroon didn") and unbalanced
#    parentheses ("France (Cameroon") are rejected; an initial's period no longer truncates a name ("Warren G. Harding").
ADAPTER_VERSION = "v1.4"
_ABSTAIN2_RE = re.compile(r"\b(?:(?:does|do|did) not (?:specify|mention|state|say|provide|give|contain|include)|is not an? (?:country|state|city|person|place)|"
                          r"no \w+(?: \w+)? (?:is|are|was|were) (?:mentioned|provided|given|stated|available|listed))\b", re.I)
_WH_START = re.compile(r"^(?:who|whom|whose|what|when|where|which|why|how)\b", re.I)
_CITE_RE = re.compile(r"^\[\s*\d+\s*\]|\bpassages?\b", re.I)     # "[7]", "passage 3"; a bare number stays a candidate
_LEAD_CONJ = re.compile(r"^(?:both|either|between|from)\s+", re.I)
_REF_DROP = {"a", "an", "the", "to", "through", "until", "till", "and", "between", "from"}
_SET_DROP = {"of", "in", "at", "on", "for", "de", "la", "le", "du", "des", "del", "et"}
_CLAUSE_VERB = re.compile(r"\b(?:is|was|were|are|am|be|been|being|has|have|had|did|does|do|seems?|seemed|looking|based|refers?|means?|"
                          r"didn|doesn|isn|wasn|aren|weren|hasn|haven|hadn|couldn|wouldn|shouldn|won)\b|^there\b", re.I)
_INITIAL_TAIL = re.compile(r"\.\s*[A-Z][\w'’\-]*(?:\s+[A-Z][\w'’\-]*)*")
_SENT_OPEN = re.compile(r"(?:Alternatively|Also|Actually|And|Another|As|But|For|Hence|However|I|In|It|Let|Looking|Maybe|No|Now|Or|Since|So|That|The|Then|"
                        r"Therefore|These|This|Thus|Wait|We|Yes)\b")


def ref_key(s):
    """Label-free referent key of a candidate surface (v1.4): NFKC, lower case, Unicode punctuation and symbols as spaces, articles
    and range / conjunction words dropped."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in s)
    return tuple(w for w in s.split() if w not in _REF_DROP)


def same_referent(a, b):
    """True when two surfaces name the same answer hypothesis: equal keys, or one key a contiguous token run of the other."""
    ka, kb = ref_key(a), ref_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    short, long_ = (ka, kb) if len(ka) <= len(kb) else (kb, ka)
    n = len(short)
    if any(long_[i:i + n] == short for i in range(len(long_) - n + 1)):
        return True
    sa, sb = {w for w in ka if w not in _SET_DROP}, {w for w in kb if w not in _SET_DROP}
    return bool(sa) and bool(sb) and (sa <= sb or sb <= sa)


def _cut_clause(s):
    """v1.4 clause cut: like _CLAUSE_CUT, but an "and" followed by a capitalised word or a number continues the phrase ("or" cuts)."""
    pos = 0
    while True:
        m = _CLAUSE_CUT.search(s, pos)
        if not m:
            return s
        w = m.group(0).strip().lower()
        if w == "and" and re.match(r"\s*[A-Z0-9]", s[m.end():]):     # "or" always cuts: "6,643 feet or 2,025 meters" names one quantity twice
            pos = m.end(); continue
        return s[:m.start()]


# ------------------------------------------------------------------ prompt and spans (E6)
def build_prompt(example):
    """(prompt, spans) from a raw MuSiQue record; spans in prompt coordinates: passage / title per paragraph idx (as
    strings, JSON-stable), question, instr. Passages in the record's order; the display number is idx + 1."""
    parts, pos = [HEADER], len(HEADER)
    spans = {"passage": {}, "title": {}}
    for p in example["paragraphs"]:
        idx, title, body = p["idx"], p["title"], p["paragraph_text"]
        head = f"[{idx + 1}] Title: "
        block = head + title + "\n" + body + "\n\n"
        spans["title"][str(idx)] = [pos + len(head), pos + len(head) + len(title)]
        spans["passage"][str(idx)] = [pos, pos + len(head) + len(title) + 1 + len(body)]
        parts.append(block); pos += len(block)
    q = example["question"]
    qblock = QMARK + q + "\n\n"
    spans["question"] = [pos + len(QMARK), pos + len(QMARK) + len(q)]
    parts.append(qblock); pos += len(qblock)
    spans["instr"] = [pos, pos + len(INSTRUCTION)]
    parts.append(INSTRUCTION + "\n")
    return "".join(parts), spans


def prompt_version_of(prompt):
    """Which registered instruction a stored prompt carries (every version stays readable; the data on disk is the truth)."""
    for v, ins in INSTRUCTIONS_BY_VERSION.items():
        if prompt.rstrip().endswith(ins):
            return v
    raise ValueError("prompt ends with no registered instruction version")


def spans_from_prompt(prompt):
    """Recover the spans from a built prompt (the ICD convention: the prompt on disk is the source of truth)."""
    assert prompt.startswith(HEADER), "prompt does not start with the expected header"
    ins = INSTRUCTIONS_BY_VERSION[prompt_version_of(prompt)]
    instr0 = prompt.rindex(ins)
    q0 = prompt.rindex("\n\n" + QMARK, 0, instr0) + 2
    spans = {"passage": {}, "title": {}, "question": [q0 + len(QMARK), instr0 - 2], "instr": [instr0, instr0 + len(ins)]}
    marks = [m for m in _PASS_RE.finditer(prompt, 0, q0)]
    for i, m in enumerate(marks):
        end = (marks[i + 1].start() if i + 1 < len(marks) else q0) - 2
        idx = str(int(m.group(1)) - 1)
        spans["title"][idx] = [m.start(2), m.end(2)]
        spans["passage"][idx] = [m.start(), end]
    return spans


def _windows(text, start, name, kind, size):
    out, n = [], 0
    words = list(re.finditer(r"\S+", text))
    for w0 in range(0, len(words), size):
        ws = words[w0:w0 + size]
        out.append(Bucket(f"{name}:{n}", kind, start + ws[0].start(), start + ws[-1].end()))
        n += 1
    return out


def build_buckets(prompt, trace, prompt_offset=0):
    """header | passage:<idx>:<w> windows | question | instr | trace:<i> sentences | other (index 0)."""
    sp = spans_from_prompt(prompt)
    b = [Bucket("other", "other", -1, -1), Bucket("header", "header", 0, len(HEADER))]
    for idx in sorted(sp["passage"], key=int):
        s, e = sp["passage"][idx]
        b += _windows(prompt[s:e], s, f"passage:{idx}", "passage", PASSAGE_WINDOW)
    qs, qe = sp["question"]; b.append(Bucket("question", "question", qs, qe))
    i0, i1 = sp["instr"]; b.append(Bucket("instr", "instr", i0, i1))
    b += _sentences(trace, len(prompt), "trace")
    if prompt_offset:
        for x in b[1:]:
            x.start += prompt_offset; x.end += prompt_offset
    return b


# ------------------------------------------------------------------ candidates (E5; label-free)
def _clean(s):
    return s.strip().strip("\"'“”‘’").strip().rstrip(",.;:").strip()


def passage_candidates(example):
    """`cand-v1`: titles (+ base form), dates / years, quantities, capitalised phrases from the passages; deduplicated by
    the normalised form; each with its passage indices. The gold answer is never consulted."""
    found = {}                                                    # norm -> dict

    def add(surface, kind, idx, alias=None):
        surface = _clean(surface)
        if not surface:
            return
        key = qa_normalize(surface)
        if not key:
            return
        c = found.get(key)
        if c is None:
            c = found[key] = {"surface": surface, "kind": kind, "aliases": [], "passages": []}
        if alias and alias != surface and alias not in c["aliases"]:
            c["aliases"].append(alias)
        if idx not in c["passages"]:
            c["passages"].append(idx)

    n_e = 0
    for p in example["paragraphs"]:
        idx, title, body = p["idx"], p["title"], p["paragraph_text"]
        base = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
        add(title, "T", idx, alias=base if base and base != title else None)
        text = title + "\n" + body
        for m in _DATE_RE.finditer(text):
            add(m.group(0), "D", idx)
        for m in _YEAR_RE.finditer(text):
            add(m.group(0), "D", idx)
        for m in _QTY_RE.finditer(text):
            add(m.group(0), "Q", idx)
        for m in _CAP_RE.finditer(body):
            s = _TRAIL_CONNECT.sub("", m.group(0)).strip()
            words = s.split()
            if not words or len(words) > 6 or all((w.lower() in _STOP or len(w) < 3) for w in words):
                continue
            if n_e >= MAX_E_CANDIDATES:
                break
            if qa_normalize(s) not in found:
                n_e += 1
            add(s, "E", idx)
    return list(found.values())


def weak_cue_count(trace):
    return sum(1 for _ in _WEAK_CUE_RE.finditer(trace))


def is_abstention(answer):
    """The parsed answer declines to answer ("Not mentioned in the passages", "The passage does not specify ...", "X is not a country;
    ... no temperature records are mentioned") -- valid for scoring (0); from v1.4 such a trace contributes no mechanism events."""
    return bool(answer) and bool(_ABSTAIN_RE.search(answer) or _ABSTAIN2_RE.search(answer))


def has_content(s, passage_norms=()):
    """A candidate phrase must name something: a digit or a capital letter, or a passage candidate's normalised form."""
    return bool(re.search(r"[0-9A-Z]", s)) or qa_normalize(s) in passage_norms


def trace_candidates(trace, passage_cands=()):
    """Phrases the trace names after an ANSWER-ANCHORED cue (role = trace), leading hedges / articles stripped, content required,
    with the char position of their first naming."""
    pn = {qa_normalize(c["surface"]) for c in passage_cands} | {qa_normalize(a) for c in passage_cands for a in c.get("aliases", [])}
    out, seen = [], {}
    for m in _CUE_RE.finditer(trace):
        g = m.group(1)
        if re.search(r"(?:^|\s)[A-HJ-UWYZ]$", g):                  # an initial ("Warren G. Harding"; not a Roman numeral I / V / X):
            mm = _INITIAL_TAIL.match(trace, m.end(1))                 # the capture stopped at its period
            if mm and not _SENT_OPEN.match(mm.group(0).lstrip(". ")):
                g = g + mm.group(0)
        raw = _cut_clause(g)
        s = _clean(_TRAIL_CONNECT.sub("", _LEAD_CONJ.sub("", _LEAD_HEDGE.sub("", _clean(raw)))))
        words = s.split()
        if not words or len(words) > 8 or not has_content(s, pn) or _WH_START.match(s) or _CITE_RE.search(s):
            continue
        if not (s[0].isupper() or s[0].isdigit() or re.search(r"\d", s)) or _CLAUSE_VERB.search(s) or s.count("(") != s.count(")"):
            continue                                              # v1.4: a name or a value, not a clause or a lower-case description
        key = qa_normalize(s)
        if not key or key in seen:
            continue
        seen[key] = True
        out.append({"surface": s, "kind": "R", "aliases": [], "passages": [], "role": "trace", "first_pos": m.start(1) + (len(raw) - len(raw.lstrip()))})
    return out


class CandidateStore:
    """`<data>/candidates.json` -> per-example passage candidates (the extractor adds the trace-role ones per trace)."""

    def __init__(self, path, tok=None, mode="char"):
        d = json.loads(Path(path).read_text())
        self.version = d.get("version", "?"); self.examples = d["examples"]; self.tok = tok

    def for_example(self, example_id):
        return [dict(c, role="passage") for c in self.examples[example_id]]


class CandidateTrie:
    """Token sequences of every candidate surface (canonical + aliases), per spacing variant, and the prefix -> next-token
    map with the owning candidates, so competitors at token k are the other candidates' continuations of the same prefix."""

    def __init__(self, cands, tok):
        self.cands = cands
        self.ids, self.offs, self.owner = {}, {}, {}
        self.next = defaultdict(lambda: defaultdict(set))         # (spaced, prefix ids) -> {next id: {candidate idx}}
        self.first = defaultdict(set)                             # spaced -> {first ids}
        for ci, c in enumerate(cands):
            for surf in [c["surface"]] + list(c.get("aliases", [])):
                for spaced in (True, False):
                    pre = " " if spaced else ""
                    ids, offs = encode_with_offsets(tok, pre + surf)
                    if not ids or offs[-1][1] != len(pre) + len(surf):
                        continue
                    self.ids[(surf, spaced)] = ids
                    self.offs[(surf, spaced)] = [max(a - len(pre), 0) for a, _ in offs]
                    self.owner[(surf, spaced)] = ci
                    for k in range(len(ids)):
                        self.next[(spaced, tuple(ids[:k]))][ids[k]].add(ci)
                    self.first[spaced].add(ids[0])

    def surfaces(self, ci):
        c = self.cands[ci]
        return [c["surface"]] + list(c.get("aliases", []))

    def competitors(self, spaced, ref, k, ci):
        nxt = self.next.get((spaced, tuple(ref[:k])), {})
        return sorted(t for t, owners in nxt.items() if t != ref[k] and (owners - {ci}))

    def seq(self, ci, spaced):
        """The canonical surface's ids at this spacing, else at the other."""
        c = self.cands[ci]["surface"]
        return self.ids.get((c, spaced)) or self.ids.get((c, not spaced))


def _occurrences(trace, trie, cidx):
    occ = []
    for ci in cidx:
        for surf in trie.surfaces(ci):
            for m in re.finditer(r"(?<!\w)" + re.escape(surf) + r"(?!\w)", trace):
                occ.append((m.start(), m.end(), ci, surf))
    occ.sort(key=lambda o: (o[0], -(o[1] - o[0])))
    out, last_end = [], -1
    for o in occ:
        if o[0] >= last_end:
            out.append(o); last_end = o[1]
    return out


def cand_type(c):
    """Answer-role type of a candidate (label-free): date, quantity or entity -- from its kind when passage-derived, from its
    text when trace- or answer-derived. A P2C contrast is only drawn between candidates of the same type (the user's decision
    of 2026-10-23: "1960" and "Rice University" are not competing answers)."""
    k = c.get("kind")
    if k == "D":
        return "date"
    if k == "Q":
        return "quantity"
    if k in ("T", "E"):
        return "entity"
    t = c["surface"].strip()
    if _YEAR_RE.fullmatch(t) or _DATE_RE.fullmatch(t) or re.fullmatch(r"(?:mid-|early |late |the )?\d{3,4}s?(?:\s*(?:–|—|-|--|to|until)\s*\d{3,4}s?)?", t, re.I):
        return "date"
    if _QTY_RE.fullmatch(t) or re.fullmatch(r"[\d,]+(?:\.\d+)?", t):
        return "quantity"
    return "entity"


def final_answer_span(trace):
    """(start, end) of the answer text on the final `Answer:` line, in trace coordinates, or None."""
    if "</think>" in trace:
        base = trace.rindex("</think>") + len("</think>"); tail = trace[base:]
    elif "<think>" in trace:
        return None
    else:
        base, tail = 0, trace
    ms = list(_ANS_RE.finditer(tail))
    if not ms:
        return None
    m = ms[-1]; raw = m.group(1)
    lead = len(raw) - len(raw.lstrip("\"'“”‘’ ")); core = _clean(raw)
    a0 = base + m.start(1) + lead
    return (a0, a0 + len(core)) if core else None


def extract_events(trace, tok, ctx, gold, seed=0, example_id=None, n_null=N_NULL):
    """Events of one trace; `ctx` = the example's passage candidates (CandidateStore.for_example). Returns (events, summary);
    summary["surfaces"] (code -> surfaces) is what teacher_events needs as its ctx.

    Sites (spec v1.1, the user's decision of 2026-10-23): the FINAL answer line is the primary event location -- P2 at every
    trie-divergent token of the emitted answer there, P2C there against every earlier-named, type-compatible alternative,
    never subject to the pair cap; reasoning mentions are secondary (`site = "trace"`: P2 at a decision candidate's first
    mention, P2C against earlier alternatives, at most MAX_P2C_PER_PAIR per pair, counted separately)."""
    pc = [dict(c) for c in (ctx or [])]
    rc = trace_candidates(trace, pc)
    answer, ok_parse = parse_answer(trace, None)
    abstained = is_abstention(answer)
    cands = pc + rc
    norm_index = {qa_normalize(c["surface"]): i for i, c in enumerate(cands)}
    for i, c in enumerate(cands):
        for a in c.get("aliases", []):
            norm_index.setdefault(qa_normalize(a), i)
    a_key = qa_normalize(answer) if answer else ""
    in_passage = bool(a_key) and any(a_key == qa_normalize(x) for c in pc for x in [c["surface"]] + list(c.get("aliases", [])))
    in_trace = bool(a_key) and any(a_key == qa_normalize(c["surface"]) for c in rc)
    a_idx = norm_index.get(a_key) if a_key else None
    if answer and a_idx is None:
        cands.append({"surface": answer, "kind": "A", "aliases": [], "passages": [], "role": "answer"}); a_idx = len(cands) - 1
    trie = CandidateTrie(cands, tok)
    decision = sorted({i for i, c in enumerate(cands) if c.get("role") in ("trace", "answer")} | ({a_idx} if a_idx is not None else set()))
    ids, offsets = encode_with_offsets(tok, trace)
    occ = [] if abstained else _occurrences(trace, trie, decision)      # v1.4: an abstaining trace contributes no mechanism events
    fspan = final_answer_span(trace)
    gold_norm = set()
    if gold:
        g = gold if isinstance(gold, dict) else {"answer": gold if isinstance(gold, str) else "", "aliases": []}
        gold_norm = {qa_normalize(x) for x in [g.get("answer", "")] + list(g.get("aliases", [])) if x}
    types = [cand_type(c) for c in cands]
    events, cand_tokens = [], set()
    first_idx, named, earlier_occ, p2c_count = {}, [], defaultdict(list), defaultdict(int)
    n_bad = prefix_pairs = type_mismatch = same_ref = 0
    final_seen = False
    for start, end, ci, surf in occ:
        toks = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        spaced = bool(toks) and offsets[toks[0]][0] < start
        ref = trie.ids.get((surf, spaced))
        ok = bool(toks) and ref is not None and [ids[i] for i in toks] == ref and offsets[toks[-1]][1] == end and len(toks) == len(ref)
        cand_tokens.update(toks)
        code = cands[ci]["surface"]
        is_gold = qa_normalize(code) in gold_norm
        is_first = ci not in first_idx
        is_final = bool(fspan) and ci == a_idx and start >= fspan[0] and end <= fspan[1] and not final_seen
        site = "final" if is_final else "trace"
        offs = trie.offs.get((surf, spaced), [])
        if is_first:
            mi = len(first_idx); first_idx[ci] = mi
        mi = first_idx[ci]
        if (is_first or is_final) and (not ok or toks[0] == 0):
            n_bad += 1
        elif is_first or is_final:                                 # P2: the first reasoning mention (secondary) and the final line (primary)
            sib_prior = any(cj != ci for cj in named)
            for k in range(len(ref)):
                comp = trie.competitors(spaced, ref, k, ci)
                if not comp:
                    continue
                events.append(Event("P2", toks[k] - 1, ref[k], comp, code, mi, offs[k], surf[:offs[k]], is_gold, sib_prior, tokenization_ok=ok, site=site))
        if ok and toks[0] > 0:
            for cj in named:
                if cj == ci:
                    continue
                if any(same_referent(x, y) for x in [cands[ci]["surface"]] + list(cands[ci].get("aliases", []))
                       for y in [cands[cj]["surface"]] + list(cands[cj].get("aliases", []))):
                    same_ref += 1; continue                       # v1.4: the same answer hypothesis, not a competing one
                if types[cj] != types[ci]:
                    type_mismatch += 1; continue
                ref_j = trie.seq(cj, spaced)
                if not ref_j:
                    continue
                kd = next((k for k in range(min(len(ref), len(ref_j))) if ref[k] != ref_j[k]), None)
                if kd is None:
                    prefix_pairs += 1; continue
                S = [t for lst in earlier_occ[ci] for t in lst]
                N = [t for lst in earlier_occ[cj] for t in lst]
                if not is_final:
                    if p2c_count[(ci, cj)] >= MAX_P2C_PER_PAIR or (not is_first and not S):
                        continue
                    p2c_count[(ci, cj)] += 1
                events.append(Event("P2C", toks[kd] - 1, ref[kd], [ref_j[kd]], code, mi, offs[kd], surf[:offs[kd]], is_gold, True,
                                    sibling=cands[cj]["surface"], repeat=not is_first, S_positions=S, N_positions=N, tokenization_ok=ok, site=site))
        if is_final:
            final_seen = True
        if ci not in named:
            named.append(ci)
        earlier_occ[ci].append(list(toks))
    rng = random.Random(seed)
    near = set()
    for t in cand_tokens:
        near.update(range(t - NULL_GAP, t + NULL_GAP + 1))
    cand_pos = [i for i in range(1, len(ids) - 1) if i not in near]
    rng.shuffle(cand_pos)
    firsts = sorted(trie.first.get(True, set()))
    if len(firsts) >= 2 and not abstained:
        for q in sorted(cand_pos[:n_null]):
            tid = rng.choice(firsts)
            events.append(Event("NULL", q, tid, [t for t in firsts if t != tid]))
    events.sort(key=lambda e: (-e.q, e.kind))
    summary = {"n_tokens": len(ids), "n_occurrences": len(occ), "n_first_mentions": len(first_idx), "n_bad_tokenization": n_bad,
               "prefix_pairs": prefix_pairs, "type_mismatch_pairs": type_mismatch, "answer": answer, "answer_valid": ok_parse,
               "answer_in_passage_candidates": in_passage, "answer_in_trace_candidates": in_trace, "answer_in_candidates": in_passage or in_trace,
               "final_line_found": fspan is not None, "final_events": sum(1 for e in events if e.site == "final"),
               "abstained": abstained, "mechanism_excluded": "abstention" if abstained else "", "same_referent_pairs": same_ref,
               "adapter": ADAPTER_VERSION, "n_weak_cues": weak_cue_count(trace),
               "P2_final": sum(1 for e in events if e.kind == "P2" and e.site == "final"), "P2C_final": sum(1 for e in events if e.kind == "P2C" and e.site == "final"),
               "prompt_version": PROMPT_VERSION,
               "n_passage_candidates": len(pc), "n_trace_candidates": len(rc), "n_decision_candidates": len(decision),
               **{k: sum(1 for e in events if e.kind == k) for k in ("P2", "P2C", "NULL")},
               "n_P2C_with_S": sum(1 for e in events if e.kind == "P2C" and e.S_positions),
               "surfaces": {c["surface"]: [c["surface"]] + list(c.get("aliases", [])) for c in cands}}
    return events, summary


def teacher_events(events, offsets, text_offset, buckets, text, ctx=None):
    """MechEvents with the per-event spans: self_line = the ANSWER-MENTION region (every passage containing a surface of the
    event's candidate), sibling_lines = the alternative-mention region, S / N / prefix, region = self_line + S + prefix."""
    prompt = text[:text_offset]
    sp = spans_from_prompt(prompt)
    passages = {idx: (s, e) for idx, (s, e) in sp["passage"].items()}
    surfaces = (ctx or {}).get("surfaces", {}) if isinstance(ctx, dict) else {}
    low = {idx: prompt[s:e].lower() for idx, (s, e) in passages.items()}

    def mention_spans(code):
        forms = [f.lower() for f in (surfaces.get(code) or [code]) if f]
        return [passages[idx] for idx in passages if any(f in low[idx] for f in forms)]

    out = []
    for e in events:
        if e.kind not in ("P2", "P2C"):
            continue
        anchor = text_offset + offsets[e.q][1]
        while anchor < len(text) and text[anchor].isspace():
            anchor += 1
        spans = {"self_line": mention_spans(e.code), "sibling_lines": mention_spans(e.sibling) if e.sibling else [],
                 "S": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.S_positions],
                 "N": [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.N_positions]}
        code_start = anchor - e.char_index
        spans["prefix"] = [(code_start, anchor)] if anchor > code_start else []
        spans["region"] = spans["self_line"] + spans["S"] + spans["prefix"]
        out.append(M.MechEvent(e.kind, e.code, e.mention_index, e.char_index, anchor, e.target_id, list(e.competitor_ids),
                               {k: M._norm_spans(v) for k, v in spans.items()}))
    return out


# ------------------------------------------------------------------ parser, scorer, probe, donors, A / B
def parse_answer(text, valid=None, thinking=True, truncated=False):
    """(answer, ok): the last `Answer:` line after a closed </think>; a generation without a reasoning block is read from an
    `Answer:` line anywhere; truncated or unclosed -> ("", False)."""
    if truncated:
        return "", False
    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        return "", False
    else:
        tail = text
    ms = _ANS_RE.findall(tail)
    if not ms:
        return "", False
    a = _clean(ms[-1])
    return a, bool(a)


def degenerate(answer, n_gen, cap):
    return bool((n_gen is not None and cap and int(n_gen) >= int(cap)) or len(answer.split()) > MAX_ANSWER_WORDS)


def gold_list(gold):
    if isinstance(gold, dict):
        return [gold.get("answer", "")] + list(gold.get("aliases", []))
    if isinstance(gold, str):
        return [gold]
    return list(gold)


def score_example(pred, gold):
    em, f1 = qa_em_f1(pred or "", gold_list(gold))
    return {"em": em, "f1": f1}


def aggregate(rows):
    """metrics.json fields from per-example rows {pred, gold, answer_valid, hit_cap, n_gen_tokens, ...}; every row counts."""
    n = len(rows)
    sc = [score_example(r["pred"] if r.get("answer_valid") else "", r["gold"]) for r in rows]
    return {"n": n, "answer_f1": sum(s["f1"] for s in sc) / n, "answer_em": sum(s["em"] for s in sc) / n,
            "answer_valid_rate": sum(bool(r.get("answer_valid")) for r in rows) / n,
            "hit_cap_rate": sum(bool(r.get("hit_cap")) for r in rows) / n,
            "mean_gen_tokens": sum(r.get("n_gen_tokens", 0) for r in rows) / n,
            "per_instance": {"answer_f1": [s["f1"] for s in sc], "answer_em": [s["em"] for s in sc]}}


def probe_stats(txt, mode="answer"):
    a, ok = parse_answer(txt if mode != "answer" else "<think>\n</think>\n" + txt)
    return {"has_answer": ok, "answer_words": len(a.split()) if ok else 0,
            "think_closed": ("</think>" in txt) if mode != "answer" else True}


def probe_summary(out):
    n = max(len(out), 1)
    return {"probe_n_notes": len(out), "probe_has_answer": round(sum(bool(o["has_answer"]) for o in out) / n, 2),
            "probe_answer_words": round(sum(o["answer_words"] for o in out) / n, 1),
            "probe_think_closed": round(sum(bool(o["think_closed"]) for o in out) / n, 2),
            "probe_new_tokens": round(sum(o["n_new"] for o in out) / n, 1)}


def donor_compatible(e, d):
    return d.kind == e.kind and d.target_id != e.target_id


def classify_ab(pred, A, B):
    if not qa_normalize(pred):                         # an empty / article-only answer never matches an alias that normalises to ""
        return "neither"
    a = any(qa_em(pred, x) for x in A); b = any(qa_em(pred, x) for x in B)
    return "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"


# ------------------------------------------------------------------ rendering (Stage 2 of build_musique_sets.py)
def render_example(example):
    prompt, spans = build_prompt(example)
    return prompt, spans, passage_candidates(example)


def question_type(question):
    """A light audit heuristic (not used by the extractor): when -> date, how many / much / long -> quantity, else entity."""
    q = question.lower()
    if re.search(r"\b(when|what year|which year|what date)\b", q):
        return "date"
    if re.search(r"\bhow (many|much|long|old|far|tall)\b", q):
        return "quantity"
    return "entity"


class _MQ:
    spec = SPEC
    build_prompt = staticmethod(build_prompt); spans_from_prompt = staticmethod(spans_from_prompt); build_buckets = staticmethod(build_buckets)
    extract_events = staticmethod(extract_events); teacher_events = staticmethod(teacher_events); parse_answer = staticmethod(parse_answer)
    score_example = staticmethod(score_example); aggregate = staticmethod(aggregate); probe_stats = staticmethod(probe_stats)
    probe_summary = staticmethod(probe_summary); donor_compatible = staticmethod(donor_compatible); classify_ab = staticmethod(classify_ab)
    degenerate = staticmethod(degenerate); render_example = staticmethod(render_example); gold_list = staticmethod(gold_list)

    @staticmethod
    def valid_set(data_dir):
        return None

    @staticmethod
    def load_inventory(data_dir, tok, mode="char", inventory_path=None):
        return CandidateStore(Path(inventory_path) if inventory_path else Path(data_dir) / "candidates.json", tok, mode)

    @staticmethod
    def example_context(inv, example_id):
        return inv.for_example(example_id)


TASK = _MQ()
