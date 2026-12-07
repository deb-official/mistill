#!/usr/bin/env python3
"""DT-003 A1 (Stage 3): propose the evidence-flip cases and build the four condition sets -- DEVELOPMENT cohort
(the characterization notes: `data/mimic4/tr006k` with the teacher's traces `artifacts/TR-007`), never a claim.
Memo A1 §1.2 (paper repo reviews/results/A1-evidence-flip.md); PLAN/DT-003-TRANSFER-TESTS.md §1.2, §5.

A case = the teacher emitted gold A with an earlier mention of sibling B (teacher-success-conditioned). The
candidates come from W3.2's path: `mistill.events.extract_events` on the teacher's trace, the P2C events with an
earlier sibling mention (`N_positions` before q), the same per-note seed and cap (`--max-p2c`), one case per
distinct (A = emitted code, B = sibling) pair of a note. The script PROPOSES; the credentialed author approves every
case against the four-part rule (the approval SHEET with the note text is written here, in the enclave, and never
printed; the LEDGER holds ids and decisions only). Automatic pre-exclusions, each counted by reason:
  A_not_gold, A_not_emitted (A not in the teacher's final answer), B_in_gold, B_emitted (B in the final answer; the
  decision was not made against B -- kept with --allow-b-emitted), no_A_evidence (no contrastive word of A in the
  note: `evidence_edit.choose_words`), no_B_words (B has no contrastive word with a usable surface form),
  no_control (the other-chapter control pool is smaller than the evidence set), B_desc_missing, A_not_displayed,
  rebuild_mismatch (the frozen list + note do not rebuild the source prompt byte for byte).

Conditions (expected directions fixed: A / B / A / A), all from ONE frozen candidate list per case (if B is absent
from the displayed list it is inserted immediately after A and the last displayed candidate that is neither A nor B
is dropped, identically in every condition; only the order control changes order):
  original    the note as displayed;
  flipped     every occurrence of a contrastive word of A (A's description words not in B's, plural-folded stems,
              `evidence_edit.words` / `note_words`) replaced by B's contrastive words: distinct A stems in order of
              first occurrence map to B's contrastive words in B's description order, cycling (`substitute_edit`);
  irrelevant  the same NUMBER of other-chapter clinical words (W3.2's control draw: words of other chapters'
              descriptions only, R / Z excluded, same seed) changed -- --irrelevant-mode swap (default) replaces
              each by a description word of another code of the same chapter (a within-chapter swap, the flip's
              operation on another decision); filler writes W3.2's '-' filler of the word's token count;
  order       the frozen list with A and B swapped, the original note.
Each condition dir is a complete data set: <out-data>/<prefix>_<cond>/<case>/{prompt.txt, spans.json, note.txt},
manifest.jsonl (identical case order in every condition: the sampling key is (case index, sample)), inventory.json
(the source set's union inventory). spans.json carries the three usual channels plus, in prompt coordinates:
  evidence_a / evidence_b / evidence (= union)  the A / B-distinguishing words of THAT condition's note (the
                                                 KeyMask's key positions, static prompt positions);
  sham                                           control words whose TOKEN count (the Qwen3 tokenizer, shared by the
                                                 teacher and the Qwen3-4B students) matches the evidence tokens,
                                                 drawn seeded from the other-chapter pool (`sham_deficit` records a
                                                 miss); the sham mask of the causal half.
B source (memo A1 §1.1a item 5, 2026-10-16): --b-source sibling (the original rule above; default) or excludes1 -- for
every emitted gold code A of the note, B is the first usable code among A's official ICD-10-CM Excludes1 partners
(`icd10cm_tabular.Tabular.partners`: own note first, then ancestors' notes, then reverse matches; perinatal-chapter
partners last for a non-perinatal A; --max-partners tried in that order), with the author's --curated-pairs (csv:
A,B[,note]) tried FIRST as author decisions; B need not be
mentioned in the trace (an absent B is inserted into the frozen list as below). Per-partner failures (B_in_gold,
B_emitted, B_desc_missing, no_B_words, no_control) move to the next partner; an A with no usable partner is excluded
as no_excl1_partner (none at all) or no_partner_usable (all tried failed; `detail` lists them) -- the list for curation.

Flip source (memo A1 §1.1a item 6, 2026-10-16): --flip-source auto (the word-substitution flip above; default) or authored --
the flipped note is the AUTHOR'S minimal edit read from <--authored-dir>/<case_id>/note_flipped.txt (exported by
ef_author_export.py); the evidence spans are the word-level diff between the original and the authored note (the edit
list reproduces the authored text byte for byte), the irrelevant control changes as many other-chapter clinical words as
the author changed, the sham mask is token-matched to the authored edit, the order control is unchanged. A case whose
authored file is missing or identical to the original is excluded as flip_not_authored.

Artifacts under --out: cases.jsonl (ids, codes, counts, hashes -- no text), approval_ledger.csv (existing decisions
are preserved on a rebuild), exclusions.csv, cohort_row.json (the manifest row's cells), approval_sheet/<case>.md
(ENCLAVE: note text; never displayed). stdout: counts and ids only.

  python scripts/rebuttal/ef_build_cases.py --data $D/data/mimic4/tr006k --run-dir $D/artifacts/TR-007 \
      --tokenizer $D/models/Qwen3-14B --out-data $D/data/mimic4 --set-prefix ef_dev \
      --out $D/artifacts/REBUTTAL/A1/dev --dry-run            # counts only (the cohort row)
  ... --set-prefix ef_smoke3 --out $D/artifacts/REBUTTAL/A1/smoke_dev3 --max-cases-per-note 1 --limit-cases 3
"""
import argparse, csv, hashlib, json, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ef_common import CONDS, EXPECTED, LEDGER_COLUMNS, case_id, patient            # noqa: E402
from evidence_edit import choose_words, note_words, prompt_offsets, stem, substitute_edit, words   # noqa: E402
from prose_locus import STOPWORDS, WORD_RE                                           # noqa: E402
from mistill.events import Inventory, extract_events                                 # noqa: E402
from mistill.prompts import INSTRUCTION, NOTE_MARK, build_prompt, spans_from_prompt  # noqa: E402
from icd10cm_tabular import Tabular                                                  # noqa: E402

RULE = ("Approve only if (1) A and B are mutually exclusive for the targeted condition; (2) the intended evidence "
        "actually changes direction in the flipped text; (3) the remaining context is coherent (negation, temporal "
        "status, other conditions, numeric or descriptive evidence not contradicted); (4) the control edits preserve "
        "the A / B judgment. Record accept / exclude + reason code 1-4 or other in approval_ledger.csv.")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def ok_word(w):
    return len(w) >= 4 and w.isalpha() and w not in STOPWORDS


def control_pool(nw, dw, A, B, by_letter):
    """The other-chapter clinical-word pool exactly as choose_words draws its `control` from (indices into nw)."""
    wc, ws = dw.get(A, set()), dw.get(B, set())
    own = by_letter.get(A[0], set()) | by_letter.get(B[0], set()) | wc | ws
    generic = by_letter.get("R", set()) | by_letter.get("Z", set())
    other = set().union(*(v for L, v in by_letter.items() if L not in (A[0], B[0], "R", "Z"))) - own - generic
    return [i for i, (_, _, w) in enumerate(nw) if ok_word(w) and w in other], own, generic


def span_tokens(offs, c0, c1):
    """Token indices (of the chat-templated prompt) overlapping the prompt-coordinate char span [c0, c1)."""
    import bisect
    starts = [a for a, _ in offs]
    t = max(bisect.bisect_right(starts, c0) - 1, 0)
    out = []
    while t < len(offs) and offs[t][0] < c1:
        if offs[t][1] > c0:
            out.append(t)
        t += 1
    return out


def match_tokens(cands, size, target, rng, tries=60):
    """Seeded draw of words from `cands` whose token counts (`size[i]`) sum to `target`; returns (sorted picks,
    deficit = target - achieved; 0 = exact)."""
    best = None
    for _ in range(tries):
        order = rng.permutation(len(cands)) if cands else []
        pick, tot = [], 0
        for j in order:
            i = cands[j]
            if tot + size[i] <= target:
                pick.append(i); tot += size[i]
                if tot == target:
                    break
        if tot == target:
            return sorted(pick), 0
        if best is None or abs(target - tot) < abs(target - best[1]):
            best = (sorted(pick), tot)
    return (best[0], target - best[1]) if best else ([], target)


def shift_spans(spans, edits):
    """Map untouched char spans through substitutions [(c0, c1, rep)] (same coordinates). Spans overlapping an edit
    are dropped."""
    out = []
    for a, b in spans:
        if any(c0 < b and c1 > a for c0, c1, _ in edits):
            continue
        d = sum(len(rep) - (c1 - c0) for c0, c1, rep in edits if c1 <= a)
        out.append((a + d, b + d))
    return out


def authored_edits(orig, new):
    """Word-level diff of the author's flipped note against the original -> (edits, evidence_edits, words changed in orig,
    words written). Each maximal run of changed words between two equal-word anchors becomes ONE substitution that replaces
    everything between the anchors (words and gaps) by the corresponding stretch of the authored text, so the edit list
    rebuilds `new` byte for byte by construction (checked); whitespace changes inside equal runs are rebuilt as gap edits.
    `evidence_edits` are the runs that change at least one non-whitespace character (whitespace-only changes are never
    evidence); their spans exclude the leading / trailing whitespace of the run (23:55 ET Oct 16: multi-edit authored notes
    had collapsed into one giant span under the previous per-opcode rebuild)."""
    import difflib, re as _re
    wre = _re.compile(r"\S+")
    ow = [(m.start(), m.end()) for m in wre.finditer(orig)]; nw_ = [(m.start(), m.end()) for m in wre.finditer(new)]
    sm = difflib.SequenceMatcher(a=[orig[a:b] for a, b in ow], b=[new[a:b] for a, b in nw_], autojunk=False)
    ops = sm.get_opcodes()
    edits, ev, n_old, n_new = [], [], 0, 0
    k = 0
    while k < len(ops):
        tag, i1, i2, j1, j2 = ops[k]
        if tag == "equal":
            for w in range(i1, i2 - 1):                                   # gap changes inside an equal run
                go = orig[ow[w][1]:ow[w + 1][0]]; gn = new[nw_[j1 + w - i1][1]:nw_[j1 + w - i1 + 1][0]]
                if go != gn:
                    edits.append((ow[w][1], ow[w + 1][0], gn))
            k += 1; continue
        # a maximal run of non-equal opcodes
        ri1, rj1 = i1, j1
        while k < len(ops) and ops[k][0] != "equal":
            _, _, i2, _, j2 = ops[k]; k += 1
        ri2, rj2 = i2, j2
        c0 = ow[ri1 - 1][1] if ri1 > 0 else 0
        c1 = ow[ri2][0] if ri2 < len(ow) else len(orig)
        a_new = nw_[rj1 - 1][1] if rj1 > 0 else 0
        b_new = nw_[rj2][0] if rj2 < len(nw_) else len(new)
        rep = new[a_new:b_new]
        edits.append((c0, c1, rep)); n_old += ri2 - ri1; n_new += rj2 - rj1
        if orig[c0:c1].strip() or rep.strip():
            ev.append((c0, c1, rep))
    if ow and nw_ and ops:                                                  # leading / trailing gaps next to an equal anchor
        if ops[0][0] == "equal" and orig[:ow[0][0]] != new[:nw_[0][0]]:
            edits.append((0, ow[0][0], new[:nw_[0][0]]))
        if ops[-1][0] == "equal" and orig[ow[-1][1]:] != new[nw_[-1][1]:]:
            edits.append((ow[-1][1], len(orig), new[nw_[-1][1]:]))
    edits.sort(key=lambda e: e[0])
    rebuilt, _ = substitute_edit(orig, edits)
    assert rebuilt == new, "authored rebuild mismatch"
    return edits, ev, n_old, n_new


def trim_span(text, a, b):
    """[a, b) without its leading / trailing whitespace (an empty result stays empty at a)."""
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def match_case(src, rep):
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if src[:1].isupper():
        return rep[:1].upper() + rep[1:]
    return rep


def mark(note, groups):
    """The note with char spans bracketed for the approval sheet: groups = [(spans, open, close)] (note coords)."""
    marks = []
    for spans, o, c in groups:
        for a, b in spans:
            marks.append((a, b, o, c))
    marks.sort(key=lambda x: x[0])
    out, last = [], 0
    for a, b, o, c in marks:
        if a < last:
            continue
        out += [note[last:a], o, note[a:b], c]; last = b
    out.append(note[last:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="source set (tr006k): manifest.jsonl, inventory.json, <ex>/prompt.txt")
    ap.add_argument("--run-dir", required=True, help="the teacher's traces on it (TR-007): examples/<ex>/{trace.txt, record.json}")
    ap.add_argument("--tokenizer", required=True, help="the Qwen3 tokenizer dir (events; token counts of the mask channels)")
    ap.add_argument("--out-data", required=True, help="where the condition sets go (data/mimic4)")
    ap.add_argument("--set-prefix", default="ef_dev", help="<prefix>_<cond> set dirs")
    ap.add_argument("--out", required=True, help="artifact dir: cases.jsonl, ledger, exclusions, cohort_row.json, approval_sheet/")
    ap.add_argument("--max-p2c", type=int, default=20, help="W3.2's per-note P2C cap and seed (0 = all)")
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    ap.add_argument("--limit-notes", type=int, default=0)
    ap.add_argument("--notes", default="", help="comma-separated example ids to restrict to")
    ap.add_argument("--max-cases-per-note", type=int, default=0, help="0 = every eligible pair")
    ap.add_argument("--max-cases-per-patient", type=int, default=0, help="0 = no cap (the _full / _nodx variants of a note are one patient)")
    ap.add_argument("--limit-cases", type=int, default=0, help="stop after this many cases (manifest order)")
    ap.add_argument("--cohort", default="development", help="cohort label written to cohort_row.json (development | EF-conf-proposals | EF-conf)")
    ap.add_argument("--only-notes-file", default="", help="restrict the build to the example_ids listed one per line (EF-conf: the first K proposals in draw order; the rest are not reached, not excluded)")
    ap.add_argument("--selection-file", default="", help="authored: JSON manifest {k, cases: [{case_id, example_id, A, B}], cases_sha256} of the EXACT proposals to process (the first K in draw order); only these are built or recorded, an unchanged one consumes its place, a missing authored file for any of them is fatal")
    ap.add_argument("--allow-b-emitted", action="store_true")
    ap.add_argument("--irrelevant-mode", choices=("swap", "filler"), default="swap")
    ap.add_argument("--b-source", choices=("sibling", "excludes1"), default="sibling",
                    help="sibling: W3.2's earlier-mentioned same-category sibling (original rule); excludes1: A's ICD-10-CM Excludes1 partners (+ curated fallback)")
    ap.add_argument("--tabular", default="", help="icd10cm-tabular-<FY>.xml (required for --b-source excludes1; also supplies B descriptions)")
    ap.add_argument("--curated-pairs", default="", help="csv A,B[,note]: author-curated exclusive pairs, tried after the Excludes1 partners")
    ap.add_argument("--max-partners", type=int, default=10, help="Excludes1 partners tried per A, in rank order")
    ap.add_argument("--flip-source", choices=("auto", "authored"), default="auto", help="auto: word-substitution flip; authored: the author's note_flipped.txt")
    ap.add_argument("--authored-dir", default="", help="<dir>/<case_id>/note_flipped.txt (default <out>/authored)")
    ap.add_argument("--dry-run", action="store_true", help="count eligibility and write cohort_row / exclusions only")
    ap.add_argument("--force", action="store_true", help="rewrite existing case dirs")
    args = ap.parse_args()
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if args.notes:
        keep = set(args.notes.split(","))
        manifest = [m for m in manifest if m["example_id"] in keep]
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists() and (p / "record.json").exists()}
    order = [m for m in manifest if m["example_id"] in have]
    only_notes = None
    if args.only_notes_file:
        only_notes = [l.strip() for l in Path(args.only_notes_file).read_text().splitlines() if l.strip()]
        keep = set(only_notes); order = [m for m in order if m["example_id"] in keep]
        log(f"only-notes-file: {len(only_notes)} listed, {len(order)} present with traces")
    selection = None; sel_by_note = {}
    if args.selection_file:
        selection = json.loads(Path(args.selection_file).read_text())
        for c in selection["cases"]:
            assert c["example_id"] not in sel_by_note, f"selection: two proposals for note {c['example_id']}"
            sel_by_note[c["example_id"]] = c
        order = [m for m in order if m["example_id"] in sel_by_note]
        missing_notes = sorted(set(sel_by_note) - {m["example_id"] for m in order})
        if missing_notes:
            sys.exit(f"selection: {len(missing_notes)} selected notes have no trace in the run dir: {missing_notes[:5]}")
        log(f"selection-file: {len(selection['cases'])} proposals (k = {selection.get('k')}), {len(order)} notes")
    if args.limit_notes:
        order = order[: args.limit_notes]
    inv_list = json.loads((data / "inventory.json").read_text())
    inv_desc = {c: d for c, d in inv_list}
    authored = Path(args.authored_dir) if args.authored_dir else out / "authored"
    author_unchanged, authored_missing = [], []          # authored mode: the author's exclusions (ledger rows) / export errors (fatal)
    if args.flip_source == "authored":
        log(f"flip source: AUTHORED notes under {authored} (word-level diff = the evidence spans)")
    tab, curated = None, {}
    if args.b_source == "excludes1":
        if not args.tabular:
            sys.exit("--b-source excludes1 needs --tabular")
        tab = Tabular(args.tabular)
        if args.curated_pairs:
            with open(args.curated_pairs, newline="") as f:
                for r in csv.DictReader(f):
                    if (r.get("A") or "").strip() and (r.get("B") or "").strip():
                        curated.setdefault(r["A"].strip(), []).append(r["B"].strip())
        log(f"B source: Excludes1 partners from {args.tabular} ({len(tab.desc_of)} codes), max {args.max_partners} tried per A; "
            f"curated pairs: {sum(len(v) for v in curated.values())} for {len(curated)} A codes")
    def desc_lookup(c, desc_of):
        return desc_of.get(c) or inv_desc.get(c) or (tab.desc(c) if tab else "")
    inv = Inventory(list(inv_desc), tok, mode=args.event_mode)
    log(f"build cases: {len(order)} notes with traces ({len({patient(m['example_id']) for m in order})} patients); "
        f"union inventory {len(inv_desc)} codes; prefix {args.set_prefix}; mode {args.irrelevant_mode}{' DRY RUN' if args.dry_run else ''}")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE.parent, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    excl, cases, rows_by_cond = [], [], {c: [] for c in CONDS}
    n_events = n_pairs = 0
    per_patient = Counter()
    for m in order:
        if args.limit_cases and len(cases) >= args.limit_cases:
            break
        ex = m["example_id"]
        if args.max_cases_per_patient and per_patient[patient(ex)] >= args.max_cases_per_patient:
            continue
        trace = (run / "examples" / ex / "trace.txt").read_text()
        rec = json.loads((run / "examples" / ex / "record.json").read_text())
        pred = set(rec.get("pred") or [])
        gold = list(m["gold"])
        prompt = (data / ex / "prompt.txt").read_text()
        events, summ = extract_events(trace, tok, inv, gold, seed=0)
        cand = [i for i, e in enumerate(events) if e.kind == "P2C" and any(p < e.q for p in e.N_positions)]
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 7)
        if args.max_p2c and len(cand) > args.max_p2c:
            cand = sorted(rng.choice(cand, size=args.max_p2c, replace=False).tolist())
        n_events += len(cand)
        items = []                                   # (A, [B candidates in order], event indices, source labels)
        if args.b_source == "sibling":
            pairs = {}
            for i in cand:
                pairs.setdefault((events[i].code, events[i].sibling), []).append(i)
            items = [(A, [B], evs, ["sibling"]) for (A, B), evs in pairs.items()]
        else:
            emitted = [c for c in gold if c in pred]
            q_of = {}
            for i, e in enumerate(events):
                if e.code in emitted:
                    q_of.setdefault(e.code, e.q)
            emitted.sort(key=lambda c: (q_of.get(c, 10**9), c))
            for A in emitted:
                ps = tab.partners(A)
                if not A.startswith("P"):            # perinatal-chapter partners cannot apply to these adult notes: tried last (fixed 15:10 ET Oct 16)
                    ps = [b for b in ps if not b.startswith("P")] + [b for b in ps if b.startswith("P")]
                ps = ps[: args.max_partners]
                labels = ["excludes1"] * len(ps)
                cur = [b for b in curated.get(A, []) if b]                 # author-curated pairs are decisions: tried FIRST (22:05 ET Oct 16)
                ps = cur + [b for b in ps if b not in cur]; labels = ["curated"] * len(cur) + labels[: len(ps) - len(cur)]
                evs = [i for i, e in enumerate(events) if e.code == A]
                items.append((A, ps, evs, labels))
        if not items:
            continue
        sp = spans_from_prompt(prompt)
        display = list(sp["line"].keys())
        desc_of = {c: prompt[a:b] for c, (a, b) in sp["desc"].items()}
        dw = {c: words(t) for c, t in desc_of.items()}
        by_letter = {}
        for c, ws_ in dw.items():
            by_letter.setdefault(c[0], set()).update(ws_)
        surface = {}
        for c, t in desc_of.items():
            for w in WORD_RE.findall(t):
                if len(w) >= 4 and w.lower() not in STOPWORDS:
                    surface.setdefault(stem(w.lower()), w.lower())
        nw = note_words(prompt)
        n0 = prompt.index(NOTE_MARK) + len(NOTE_MARK)
        n1 = prompt.rindex(INSTRUCTION)
        note_body = prompt[n0:n1]
        if note_body.endswith("\n\n"):
            note_body = note_body[:-2]
        note_stems = {w for _, _, w in nw}
        n_note_cases = 0
        def precheck(A, B):
            """The pre-exclusions of one (A, B) candidate; returns (reason, payload). Same order and reasons as the original
            sibling rule; in excludes1 mode a B-level reason moves on to the next partner, an A-level one ends the item."""
            if A not in gold:
                return "A_not_gold", None
            if A not in pred:
                return "A_not_emitted", None
            if B in gold:
                return "B_in_gold", None
            if B in pred and not args.allow_b_emitted:
                return "B_emitted", None
            if A not in display:
                return "A_not_displayed", None
            b_desc = desc_lookup(B, desc_of)
            if not b_desc:
                return "B_desc_missing", None
            if B not in dw:
                dw[B] = words(b_desc)
                for w in WORD_RE.findall(b_desc):
                    if len(w) >= 4 and w.lower() not in STOPWORDS:
                        surface.setdefault(stem(w.lower()), w.lower())
            r_pair = np.random.default_rng(int.from_bytes((ex + A + B).encode()[-6:], "little"))
            ch, info = choose_words(nw, dw, A, B, r_pair, by_letter)
            if ch is None:
                return "no_A_evidence", None
            cs = dw[B] - dw[A]
            b_words = []
            for w in WORD_RE.findall(b_desc):
                st = stem(w.lower())
                if st in cs and ok_word(st) and st not in [x[0] for x in b_words]:
                    b_words.append((st, w.lower()))
            if not b_words:
                return "no_B_words", None
            if "control" not in ch:
                return "no_control", None
            return None, (ch, info, cs, b_desc, b_words)
        A_LEVEL = ("A_not_gold", "A_not_emitted", "A_not_displayed", "no_A_evidence")
        for A, b_cands, evs, labels in items:
            if args.limit_cases and len(cases) >= args.limit_cases:
                break
            if args.max_cases_per_note and n_note_cases >= args.max_cases_per_note:
                break
            if args.max_cases_per_patient and per_patient[patient(ex)] >= args.max_cases_per_patient:
                break
            if selection is not None:                                 # exactly the selected proposal of this note, nothing else
                want = sel_by_note[ex]
                if A != want["A"]:
                    continue
                pairs_ = [(b_, l_) for b_, l_ in zip(b_cands, labels) if b_ == want["B"]]
                if not pairs_:
                    sys.exit(f"selection: the selected partner {want['B']} for {ex} / {A} is not among the candidates now (proposal not reproducible)")
                b_cands, labels = [pairs_[0][0]], [pairs_[0][1]]
            n_pairs += 1
            if not b_cands:
                excl.append({"example_id": ex, "A": A, "B": "", "reason": "no_excl1_partner", "detail": ""}); continue
            tried, chosen = [], None
            for rank, (B, label) in enumerate(zip(b_cands, labels)):
                reason, payload = precheck(A, B)
                if reason is None:
                    chosen = (B, label, rank, payload); break
                tried.append(f"{B}:{reason}")
                if reason in A_LEVEL:
                    break
            if selection is not None and chosen is None:
                sys.exit(f"selection: the selected proposal {case_id(ex, A, want['B'])} fails precheck now ({tried}); proposal not reproducible")
            if chosen is None:
                if len(b_cands) == 1:                                   # the sibling rule: the raw reason, as before
                    excl.append({"example_id": ex, "A": A, "B": b_cands[0], "reason": tried[0].split(":", 1)[1], "detail": ""}); continue
                last = tried[-1].split(":", 1)[1]
                excl.append({"example_id": ex, "A": A, "B": "", "reason": last if last in A_LEVEL else "no_partner_usable",
                             "detail": ";".join(tried)}); continue
            B, b_source, partner_rank, (ch, info, cs, b_desc, b_words) = chosen
            # ---- frozen candidate list
            cands = [(c, desc_of[c]) for c in display]
            b_inserted, dropped = False, None
            if B not in display:
                iA = display.index(A)
                cands.insert(iA + 1, (B, b_desc))              # b_desc: displayed list, inventory or tabular (an Excludes1 partner may be outside the inventory)
                for j in range(len(cands) - 1, -1, -1):
                    if cands[j][0] not in (A, B):
                        dropped = cands.pop(j)[0]; break
                b_inserted = True
            pos = {c: j for j, (c, _) in enumerate(cands)}
            swapped = list(cands)
            swapped[pos[A]], swapped[pos[B]] = cands[pos[B]], cands[pos[A]]
            # ---- edits in note coordinates
            cid = case_id(ex, A, B)
            pool, own, generic = control_pool(nw, dw, A, B, by_letter)
            if args.flip_source == "authored":
                cdir = authored / cid; fp = cdir / "note_flipped.txt"
                if not fp.exists():
                    if selection is not None or cdir.exists():       # a selected / exported proposal without its file: an export or path error, fatal
                        authored_missing.append(cid)
                        if selection is not None:
                            break
                        continue
                    excl.append({"example_id": ex, "A": A, "B": B, "reason": "flip_not_exported", "detail": ""}); continue   # never a proposal
                if fp.read_text() == note_body:                       # the author's exclusion: keeps its ledger row (decision exclude, reason the author's)
                    excl.append({"example_id": ex, "A": A, "B": B, "reason": "flip_not_authored", "detail": "identical"})
                    author_unchanged.append({"case_id": cid, "A": A, "B": B})
                    if selection is not None:                         # the unchanged proposal consumes its place; no other pair of this note is tried
                        break
                    continue
                authored_text = fp.read_text()
                all_edits, flip_edits, n_old_words, n_new_words = authored_edits(note_body, authored_text)
                note_flip, all_spans = substitute_edit(note_body, all_edits)
                assert note_flip == authored_text
                ev_keys = {(c0, c1) for c0, c1, _ in flip_edits}
                flip_spans = [trim_span(note_flip, *sp) for (c0, c1, _), sp in zip(sorted(all_edits, key=lambda e: e[0]), all_spans) if (c0, c1) in ev_keys]
                flip_spans = [sp for sp in flip_spans if sp[1] > sp[0]]
                a_slots = [(ta, tb, note_body[ta:tb]) for ta, tb in (trim_span(note_body, c0, c1) for c0, c1, _ in flip_edits) if tb > ta]
                b_present = []
                a_order = [seg for _, _, seg in a_slots]
                a_to_b = {(note_body[c0:c1].strip() or f"<insert@{c0}>"): rep.strip() for c0, c1, rep in flip_edits}
                b_words = [(rep, rep) for _, _, rep in flip_edits if rep.strip()] or [("", "")]
                n_ws_edits = len(all_edits) - len(flip_edits)
                n_ctrl = max(1, n_old_words, n_new_words)
                r_ctrl = np.random.default_rng(int.from_bytes((ex + A + B).encode()[-6:], "little") + 303)
                ctrl_idx = sorted(r_ctrl.choice(pool, size=min(n_ctrl, len(pool)), replace=False).tolist()) if pool else []
                flip_meta = {"flip_source": "authored", "n_flip_edits": len(flip_edits), "n_whitespace_edits": n_ws_edits,
                             "n_words_changed_orig": n_old_words, "n_words_new": n_new_words, "control_deficit": n_ctrl - len(ctrl_idx)}
            else:
                a_slots = [(nw[i][0] - n0, nw[i][1] - n0, nw[i][2]) for i in ch["evidence"]]
                b_present = [(nw[i][0] - n0, nw[i][1] - n0) for i in ch.get("sibling", [])]
                a_order = []
                for _, _, st in a_slots:
                    if st not in a_order:
                        a_order.append(st)
                a_to_b = {st: b_words[j % len(b_words)][1] for j, st in enumerate(a_order)}
                flip_edits = [(c0, c1, match_case(note_body[c0:c1], a_to_b[st])) for c0, c1, st in a_slots]
                note_flip, flip_spans = substitute_edit(note_body, flip_edits)
                ctrl_idx = ch["control"]
                flip_meta = {"flip_source": "auto"}
            irr_edits, irr_meta = [], []
            r_irr = np.random.default_rng(int.from_bytes((ex + A + B).encode()[-6:], "little") + 101)
            for i in ctrl_idx:
                c0, c1, w = nw[i][0] - n0, nw[i][1] - n0, nw[i][2]
                rep = None
                if args.irrelevant_mode == "swap":
                    letters = sorted(L for L, st_ in by_letter.items() if w in st_ and L not in (A[0], B[0], "R", "Z"))
                    for L in letters:
                        opts = sorted(x for x in by_letter[L] - own - generic - note_stems - {w} if x in surface and ok_word(x))
                        if opts:
                            rep = surface[opts[r_irr.integers(len(opts))]]; break
                if rep is None:                                   # filler mode, or no same-chapter word available
                    k = max(1, len(span_tokens(prompt_offsets(tok, prompt), nw[i][0], nw[i][1])))
                    rep = "-" + " -" * (k - 1)
                irr_edits.append((c0, c1, match_case(note_body[c0:c1], rep) if rep[0] != "-" else rep))
                irr_meta.append({"old_stem": w, "new": rep})
            note_irr, irr_spans = substitute_edit(note_body, irr_edits)
            # ---- the four prompts
            built = {}
            for cond in CONDS:
                lst = swapped if cond == "order" else cands
                note_c = note_flip if cond == "flipped" else note_irr if cond == "irrelevant" else note_body
                p_c, sp_c = build_prompt(lst, note_c)
                built[cond] = (p_c, sp_c, note_c)
            if not b_inserted and built["original"][0] != prompt:
                excl.append({"example_id": ex, "A": A, "B": B, "reason": "rebuild_mismatch"}); continue
            # ---- channels per condition (prompt coordinates) + token-matched sham
            case = {"case_id": cid, "example_id": ex, "note_id": m.get("note_id"), "patient": patient(ex), "A": A, "B": B,
                    "gold": gold, "n_gold": len(gold), "n_candidates": len(cands), "pos_A": pos[A], "pos_B": pos[B],
                    "b_inserted": b_inserted, "dropped_code": dropped, "n_pair_events": len(evs),
                    "first_event_q": int(min(events[i].q for i in evs)) if evs else -1, "n_a_slots": len(a_slots),
                    "n_distinct_a_stems": len(a_order), "n_b_words": len(b_words), "n_b_present": len(b_present),
                    "n_control_words": len(ctrl_idx), "n_control_pool": len(pool), "contrast_a": info["contrast_c"],
                    "contrast_s": info["contrast_s"], "irrelevant_mode": args.irrelevant_mode,
                    "irrelevant_filler_fallbacks": sum(1 for x in irr_meta if x["new"].startswith("-")),
                    "a_stems": a_order, "a_to_b": a_to_b, "b_source": b_source, "partner_rank": partner_rank,
                    "n_partners": len(b_cands), "partners_tried": tried, **flip_meta, "conds": {}}
            cond_rows = {}
            for cond in CONDS:
                p_c, sp_c, note_c = built[cond]
                m0 = p_c.index(NOTE_MARK) + len(NOTE_MARK)
                if cond == "flipped":
                    fe = all_edits if flip_meta["flip_source"] == "authored" else flip_edits
                    ev_a, ev_b = [], flip_spans + shift_spans(b_present, fe)
                    pool_spans = shift_spans([(nw[i][0] - n0, nw[i][1] - n0) for i in pool], fe)
                elif cond == "irrelevant":
                    ev_a = shift_spans([(a, b) for a, b, _ in a_slots], irr_edits); ev_b = shift_spans(b_present, irr_edits)
                    pool_spans = shift_spans([(nw[i][0] - n0, nw[i][1] - n0) for i in pool if i not in set(ctrl_idx)], irr_edits)
                else:
                    ev_a, ev_b = [(a, b) for a, b, _ in a_slots], list(b_present)
                    pool_spans = [(nw[i][0] - n0, nw[i][1] - n0) for i in pool]
                ev = sorted(set(ev_a) | set(ev_b))
                offs = prompt_offsets(tok, p_c)
                ev_toks = sorted({t for a, b in ev for t in span_tokens(offs, a + m0, b + m0)})
                size = {j: len(span_tokens(offs, a + m0, b + m0)) for j, (a, b) in enumerate(pool_spans)}
                r_sham = np.random.default_rng(int.from_bytes((ex + A + B).encode()[-6:], "little") + 202)
                picks, deficit = match_tokens(list(range(len(pool_spans))), size, len(ev_toks), r_sham)
                sham = [pool_spans[j] for j in picks]
                sham_toks = sorted({t for a, b in sham for t in span_tokens(offs, a + m0, b + m0)})
                sp_c = dict(sp_c)
                sp_c["evidence_a"] = [[a + m0, b + m0] for a, b in ev_a]
                sp_c["evidence_b"] = [[a + m0, b + m0] for a, b in ev_b]
                sp_c["evidence"] = [[a + m0, b + m0] for a, b in ev]
                sp_c["sham"] = [[a + m0, b + m0] for a, b in sham]
                sp_c["note_offset"] = m0
                row = {"example_id": cid, "note_example_id": ex, "note_id": m.get("note_id"), "patient": patient(ex), "split": "dev",
                       "cond": cond, "expected": EXPECTED[cond], "A": A, "B": B, "gold": gold, "n_gold": len(gold),
                       "n_candidates": len(cands), "prompt_sha256": sha16(p_c), "prompt_chars": len(p_c), "note_chars": len(note_c),
                       "pos_A": pos[A] if cond != "order" else pos[B], "pos_B": pos[B] if cond != "order" else pos[A],
                       "b_inserted": b_inserted, "dropped_code": dropped, "n_evidence_spans": len(ev), "n_sham_spans": len(sham),
                       "evidence_tokens": len(ev_toks), "sham_tokens": len(sham_toks), "sham_deficit": int(deficit),
                       "n_prompt_tokens": len(offs)}
                cond_rows[cond] = (row, p_c, sp_c, note_c)
                case["conds"][cond] = {k: row[k] for k in ("prompt_sha256", "prompt_chars", "note_chars", "n_evidence_spans",
                                                            "n_sham_spans", "evidence_tokens", "sham_tokens", "sham_deficit", "n_prompt_tokens")}
            cases.append(case)
            n_note_cases += 1
            per_patient[patient(ex)] += 1
            if args.dry_run:
                continue
            for cond in CONDS:
                row, p_c, sp_c, note_c = cond_rows[cond]
                d = Path(args.out_data) / f"{args.set_prefix}_{cond}" / cid
                if d.exists() and not args.force and (d / "prompt.txt").exists() and sha16((d / "prompt.txt").read_text()) == row["prompt_sha256"]:
                    pass
                else:
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "prompt.txt").write_text(p_c); (d / "note.txt").write_text(note_c)
                    (d / "spans.json").write_text(json.dumps(sp_c))
                rows_by_cond[cond].append(row)
            # ---- approval sheet (enclave)
            sh = out / "approval_sheet"; sh.mkdir(exist_ok=True)
            a_desc = desc_lookup(A, desc_of)
            lines = [f"# {cid}", "", RULE, "", f"A = {A} — {a_desc}", f"B = {B} — {b_desc}",
                     f"B source: {b_source} (rank {partner_rank + 1} of {len(b_cands)} candidates" + (f"; tried first: {', '.join(tried)}" if tried else "") + ")",
                     (f"flip: AUTHORED by the credentialed author ({flip_meta['n_flip_edits']} edit(s); {flip_meta['n_words_changed_orig']} words of the original changed, {flip_meta['n_words_new']} written; "
                      f"control words {len(ctrl_idx)}" + (f", pool short by {flip_meta['control_deficit']}" if flip_meta.get('control_deficit') else "") + ")") if flip_meta["flip_source"] == "authored" else "flip: automatic word substitution",
                     f"frozen list: A at {pos[A]}, B at {pos[B]}{' (inserted; dropped ' + str(dropped) + ')' if b_inserted else ''}; {len(cands)} candidates",
                     f"A words in note [[..]] {len(a_slots)}; B words present <<..>> {len(b_present)}; control words {{..}} {len(ctrl_idx)}; "
                     f"map A stem -> B word: {a_to_b}", "", "## ORIGINAL (condition 1; expected A)", "",
                     mark(note_body, [([(a, b) for a, b, _ in a_slots], "[[", "]]"), (b_present, "<<", ">>"),
                                      ([(c0, c1) for c0, c1, _ in irr_edits], "{{", "}}")]),
                     "", "## FLIPPED (condition 2; expected B)", "", mark(note_flip, [(flip_spans, "[[", "]]")]),
                     "", f"## IRRELEVANT ({args.irrelevant_mode}; condition 3; expected A)", "",
                     mark(note_irr, [(irr_spans, "{{", "}}")]), "", "## ORDER (condition 4; expected A): original note, A and B swapped in the list", ""]
            (sh / f"{cid}.md").write_text("\n".join(lines))
    if args.flip_source == "authored" and authored_missing:
        sys.exit(f"authored: {len(authored_missing)} listed proposals have no note_flipped.txt (an export or path error, not an author exclusion): {authored_missing[:5]}")
    # ---- artifacts
    reasons = Counter(e["reason"] for e in excl)
    row = {"cohort": args.cohort, "source_data": str(data), "source_run": str(run), "set_prefix": args.set_prefix,
           "notes_with_traces": len(order), "unique_patients": len({patient(m["example_id"]) for m in order}),
           "candidate_events": n_events, "candidate_pairs": n_pairs, "exclusions": dict(reasons), "n_excluded": len(excl),
           "final_cases": len(cases), "final_notes": len({c["example_id"] for c in cases}),
           "final_patients": len({c["patient"] for c in cases}), "max_p2c": args.max_p2c,
           "max_cases_per_note": args.max_cases_per_note, "max_cases_per_patient": args.max_cases_per_patient,
           "limit_cases": args.limit_cases, "only_notes_file": args.only_notes_file or None, "n_only_notes": len(only_notes) if only_notes is not None else None,
           "allow_b_emitted": args.allow_b_emitted,
           "irrelevant_mode": args.irrelevant_mode, "b_source": args.b_source, "tabular": args.tabular or None,
           "flip_source": args.flip_source, "authored_dir": str(authored) if args.flip_source == "authored" else None,
           "author_unchanged": len(author_unchanged) if args.flip_source == "authored" else None,
           "reviewed": (len(cases) + len(author_unchanged)) if args.flip_source == "authored" else None,
           "selection_file": args.selection_file or None, "n_selected": len(selection["cases"]) if selection else None,
           "selection_cases_sha256": selection.get("cases_sha256") if selection else None,
           "max_partners": args.max_partners if args.b_source == "excludes1" else None,
           "curated_pairs": {"file": args.curated_pairs or None, "n": sum(len(v) for v in curated.values())},
           "dry_run": args.dry_run, "code_commit": commit,
           "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / ("cohort_row_dry.json" if args.dry_run else "cohort_row.json")).write_text(json.dumps(row, indent=1))
    with open(out / ("exclusions_dry.csv" if args.dry_run else "exclusions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["example_id", "A", "B", "reason", "detail"]); w.writeheader()
        w.writerows([{"detail": "", **e} for e in excl])
    if not args.dry_run:
        (out / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
        led_path = out / "approval_ledger.csv"
        old = {}
        if led_path.exists():
            with open(led_path, newline="") as f:
                old = {r["case_id"]: r for r in csv.DictReader(f)}
        with open(led_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS); w.writeheader()
            seq = [(c, "") for c in cases] + [(u, "exclude") for u in author_unchanged]   # every reviewed proposal keeps its row
            for c, pre in sorted(seq, key=lambda t: t[0]["case_id"]):                      # case ids sort in draw order
                o = old.get(c["case_id"], {})
                w.writerow({"case_id": c["case_id"], "A": c["A"], "B": c["B"], "decision": o.get("decision", "") or pre,
                            "reason_code": o.get("reason_code", ""), "date": o.get("date", "")})
        # the SCORING inventory of the sets = the source inventory plus every inserted partner (an Excludes1 B may lie outside the source
        # inventory; parse_answer drops codes outside the scoring inventory, so without this a B answer scored "neither" -- found by the
        # user's review 2026-10-17 on the development pilot, 10 / 19 cases; the pilot was rescored with the corrected inventory)
        inv_rows = [list(x) for x in json.loads((data / "inventory.json").read_text())]
        have = {r[0] for r in inv_rows}
        added = []
        for c in cases:
            for code in (c["A"], c["B"]):
                if code not in have:
                    inv_rows.append([code, desc_lookup(code, {})]); have.add(code); added.append(code)
        for c in cases:
            assert c["A"] in have and c["B"] in have, f"{c['case_id']}: A / B missing from the scoring inventory"
        if added:
            log(f"scoring inventory: {len(added)} inserted code(s) added to the source inventory ({len(inv_rows)} codes): {sorted(set(added))}")
        for cond in CONDS:
            d = Path(args.out_data) / f"{args.set_prefix}_{cond}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_by_cond[cond]))
            (d / "inventory.json").write_text(json.dumps(inv_rows))
    log(f"candidates: {n_events} P2C events -> {n_pairs} {'(A, B) pairs' if args.b_source == 'sibling' else 'emitted-gold A items'}; excluded {len(excl)}: {dict(reasons)}")
    if args.b_source == "excludes1":
        need = [e for e in excl if e["reason"] in ("no_excl1_partner", "no_partner_usable")]
        log(f"for curation ({len(need)} A items without a usable Excludes1 partner): " + "; ".join(f"{e['example_id']} {e['A']}" + (f" [{e['detail']}]" if e['detail'] else "") for e in need))
        log("B sources of the built cases: " + str(dict(Counter(c["b_source"] for c in cases))))
    log(f"cases: {len(cases)} in {row['final_notes']} notes / {row['final_patients']} patients"
        + ("" if args.dry_run else f"; sets {args.set_prefix}_<cond> under {args.out_data}; artifacts in {out}"))
    for c in cases:
        o = c["conds"]["original"]; fl = c["conds"]["flipped"]
        log(f"  {c['case_id']}: A slots {c['n_a_slots']} ({c['n_distinct_a_stems']} stems) -> {c['n_b_words']} B words; B present {c['n_b_present']}; "
            f"control {c['n_control_words']} (pool {c['n_control_pool']}); list {c['n_candidates']} A@{c['pos_A']} B@{c['pos_B']}"
            f"{' inserted' if c['b_inserted'] else ''}; evidence tokens orig {o['evidence_tokens']} / flip {fl['evidence_tokens']}; "
            f"sham tokens {o['sham_tokens']} / {fl['sham_tokens']} (deficit {o['sham_deficit']} / {fl['sham_deficit']}); prompt tokens {o['n_prompt_tokens']}")
    if cases:
        ev = [c["conds"]["original"]["evidence_tokens"] for c in cases]
        log(f"evidence tokens per case (original): median {np.median(ev):.0f}, min {min(ev)}, max {max(ev)}; "
            f"B inserted in {sum(c['b_inserted'] for c in cases)} cases; filler fallbacks {sum(c['irrelevant_filler_fallbacks'] for c in cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
