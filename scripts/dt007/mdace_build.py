#!/usr/bin/env python3
"""DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7): the MDACE set in the MIMIC students' input format. CPU only; counts and rates only on
stdout (no note text is printed). Output = a source set for scripts/build_mimic_shortlist_set.py (manifest.jsonl + <ex>/note.txt +
inventory.json), plus evidence.json (the gold evidence offsets into note.txt) and BUILD.json.

Per MDACE Inpatient ICD-10 chart (v1.0, 302 charts):
  note     the chart's discharge-summary Report (category Discharge summary, description Report; the one chart with two: the one with
           more ICD-10-CM spans, ties to the lower note id); addenda and the other note types are not inputs
  format   (1) every MIMIC-III PHI placeholder `[** ... **]` (one line) becomes `___`, MIMIC-IV-Note's form, the only one the students saw;
           (2) strip_dx, byte-identical to build_mimic_trace_set_v2.strip_dx: the text is cut at the first `discharge diagnosis`
           (case-folded) and right-stripped -- the students' `nodx` arm. MDACE offsets are mapped through (1) (an edge inside a
           placeholder moves to the placeholder's edge) and a span is kept only if it ends inside the cut text
  gold     the ICD-10-CM codes with >= 1 kept span (an undotted code longer than 3 characters gets its dot after character 3), kept if
           in the students' inventory (5,651 codes); `gold_chart` = every in-inventory ICD-10-CM code annotated anywhere in the chart
  eligible >= 1 gold code. No length filter (lengths reported against the training range, 800-2,500 words)
Example ids md_<hadm_id>; split `test` for all (nothing here trains); mdace_split = MDACE's own Evidence split of the chart.

  python3 -I scripts/dt007/mdace_build.py --notes <extract>/notes.jsonl --mdace <MDACE checkout> --inventory $D/data/mimic4/dtk/inventory.json \
      --out $D/data/mimic3/mdace/src
"""
import argparse, bisect, hashlib, json, re, subprocess, sys
from collections import Counter
from pathlib import Path

DX_MARKER = "discharge diagnosis"
PHI_RE = re.compile(r"\[\*\*.*?\*\*\]")
PHI_SUB = "___"
SUBSET = "Inpatient/ICD-10/1.0"
TRAIN_WORDS = (800, 2500)


def strip_dx(text):
    """Byte-identical to build_mimic_trace_set_v2.strip_dx / mimic_retriever.strip_dx (tests/test_dt007_e.py checks it)."""
    cut = text.lower().find(DX_MARKER)
    return (text[:cut].rstrip(), True) if cut != -1 else (text, False)


class PhiMap:
    """`[** ... **]` -> `___`, with the offset map original -> normalised."""

    def __init__(self, text):
        self.reps, parts, pos, shift = [], [], 0, 0          # reps: (s, e, ns, ne) original [s, e) -> new [ns, ne)
        for m in PHI_RE.finditer(text):
            s, e = m.span(); parts.append(text[pos:s]); ns = s + shift
            parts.append(PHI_SUB); self.reps.append((s, e, ns, ns + len(PHI_SUB)))
            shift += len(PHI_SUB) - (e - s); pos = e
        parts.append(text[pos:]); self.text = "".join(parts)
        self._starts = [r[0] for r in self.reps]; self._ends = [r[1] for r in self.reps]; self._cum = []
        c = 0
        for s, e, ns, ne in self.reps:
            c += (ne - ns) - (e - s); self._cum.append(c)

    def _map(self, x, edge):
        """an offset strictly inside a placeholder moves to its edge (begin -> its start, end -> its end); any other offset shifts by
        the length change of the placeholders ending at or before it."""
        i = bisect.bisect_right(self._starts, x) - 1
        if i >= 0 and self._starts[i] < x < self._ends[i]:
            return self.reps[i][2] if edge == "begin" else self.reps[i][3]
        j = bisect.bisect_right(self._ends, x)
        return x + (self._cum[j - 1] if j else 0)

    def begin(self, b):
        return self._map(b, "begin")

    def end(self, x):
        return self._map(x, "end")


def norm_code(c):
    c = str(c).strip().upper()
    return c[:3] + "." + c[3:] if "." not in c and len(c) > 3 else c


def pick_report(notes):
    reps = [n for n in notes if n["category"].strip().casefold().startswith("discharge") and n["description"].strip() == "Report"]
    if not reps:
        return None
    cm = lambda n: sum(1 for x in n["annotations"] if x["code_system"] == "ICD-10-CM")
    return sorted(reps, key=lambda n: (-cm(n), int(n["note_id"])))[0]


def build_one(adm, row, inv_codes):
    """(record, note_text, {code: [(a, b)]}, counters) for one chart; record None when no Report or no gold."""
    cnt = Counter()
    n = pick_report(adm["notes"])
    if n is None:
        cnt["no_report"] += 1; return None, None, None, cnt
    raw = row["TEXT"]; pm = PhiMap(raw); note, removed = strip_dx(pm.text)
    spans = {}
    for x in n["annotations"]:
        if x["code_system"] != "ICD-10-CM":
            continue
        cnt["spans_cm"] += 1
        a, b = pm.begin(int(x["begin"])), pm.end(int(x["end"]))
        if not (0 <= a < b <= len(note)):
            cnt["spans_dropped_dx_cut"] += 1; continue
        c = norm_code(x["code"])
        if c not in inv_codes:
            cnt["spans_out_of_inventory"] += 1; continue
        cnt["spans_kept"] += 1
        if (a, b) not in spans.setdefault(c, []):
            spans[c].append((a, b))
    chart_cm = {norm_code(x["code"]) for m in adm["notes"] for x in m["annotations"] if x["code_system"] == "ICD-10-CM"}
    cnt["codes_cm_report"] += len({norm_code(x["code"]) for x in n["annotations"] if x["code_system"] == "ICD-10-CM"})
    cnt["codes_gold"] += len(spans)
    if not spans:
        cnt["no_gold"] += 1; return None, None, None, cnt
    words = len(note.split())
    rec = {"note_id": str(n["note_id"]), "hadm_id": int(adm["hadm_id"]), "subject_id": int(row["SUBJECT_ID"]), "gold": sorted(spans), "n_gold": len(spans),
           "gold_chart": sorted(c for c in chart_cm if c in inv_codes), "dx_section_removed": bool(removed), "note_chars": len(note), "note_words": words,
           "raw_chars": len(raw), "n_phi": len(pm.reps), "n_spans": sum(len(v) for v in spans.values()),
           "note_sha256": hashlib.sha256(note.encode()).hexdigest()[:16]}
    return rec, note, {c: sorted(v) for c, v in sorted(spans.items())}, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True); ap.add_argument("--mdace", required=True); ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "manifest.jsonl").exists():
        print(f"exists, not overwritten: {out}"); return 1
    rows = {int(r["ROW_ID"]): r for r in map(json.loads, Path(a.notes).read_text(encoding="utf8").splitlines())}
    inv_bytes = Path(a.inventory).read_bytes(); inventory = json.loads(inv_bytes); inv_codes = {c for c, _ in inventory}
    split_of = {}
    for s in ("train", "val", "test"):
        for l in (Path(a.mdace) / "splits" / "Inpatient" / f"MDace-ev-{s}.csv").read_text().split():
            split_of[int(l)] = s
    out.mkdir(parents=True, exist_ok=True)
    man, ev, tot, words, kept_frac = [], {}, Counter(), [], []
    files = sorted((Path(a.mdace) / "data" / SUBSET).glob("*.json"))
    for f in files:
        adm = json.loads(f.read_text())
        n = pick_report(adm["notes"])
        if n is None:
            tot["charts"] += 1; tot["no_report"] += 1; continue
        row = rows[int(n["note_id"])]
        assert int(float(row["HADM_ID"])) == int(adm["hadm_id"]), f"chart {adm['hadm_id']}: note {n['note_id']} belongs to another admission"
        rec, note, spans, cnt = build_one(adm, row, inv_codes)
        tot.update(cnt); tot["charts"] += 1
        if rec is None:
            continue
        ex = f"md_{rec['hadm_id']}"
        rec = {"example_id": ex, "split": "test", "arm": "nodx", "source_id": str(rec["hadm_id"]), "mdace_split": split_of.get(rec["hadm_id"], ""), **rec}
        (out / ex).mkdir(exist_ok=True); (out / ex / "note.txt").write_text(note, encoding="utf8")
        man.append(rec); ev[ex] = spans; words.append(rec["note_words"]); kept_frac.append(rec["note_chars"] / max(rec["raw_chars"], 1))
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    (out / "evidence.json").write_text(json.dumps(ev))
    (out / "inventory.json").write_bytes(inv_bytes)
    q = lambda xs, p: sorted(xs)[min(int(p * len(xs)), len(xs) - 1)] if xs else None
    card = {"rule": "PLAN/DT-007-EXPLAIN.md §7 (Stage E data)", "subset": SUBSET,
            "mdace_commit": subprocess.run(["git", "-C", a.mdace, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "notes_jsonl_sha256": hashlib.sha256(Path(a.notes).read_bytes()).hexdigest(), "inventory_sha256": hashlib.sha256(inv_bytes).hexdigest(),
            "counts": dict(sorted(tot.items())), "eligible": len(man), "by_mdace_split": dict(Counter(m["mdace_split"] for m in man)),
            "gold_per_input": {"median": q([m["n_gold"] for m in man], .5), "min": min(m["n_gold"] for m in man), "max": max(m["n_gold"] for m in man),
                               "total": sum(m["n_gold"] for m in man)},
            "spans_per_input_median": q([m["n_spans"] for m in man], .5),
            "dx_section_removed": sum(m["dx_section_removed"] for m in man), "phi_per_input_median": q([m["n_phi"] for m in man], .5),
            "note_words": {"p10": q(words, .1), "median": q(words, .5), "p90": q(words, .9), "max": max(words),
                           "in_training_range": sum(TRAIN_WORDS[0] <= w <= TRAIN_WORDS[1] for w in words)},
            "kept_char_fraction": {"p10": round(q(kept_frac, .1), 3), "median": round(q(kept_frac, .5), 3)},
            "manifest_sha256": hashlib.sha256((out / "manifest.jsonl").read_bytes()).hexdigest(),
            "evidence_sha256": hashlib.sha256((out / "evidence.json").read_bytes()).hexdigest()}
    (out / "BUILD.json").write_text(json.dumps(card, indent=1)); print(json.dumps(card, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
