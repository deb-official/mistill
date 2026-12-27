#!/usr/bin/env python3
"""Generate sanitized DT-016 result artifacts and ICML macros from M4_AUDIT_A2.json.

  python scripts/dt016/paper_numbers.py --input artifacts/DT-016/M4_AUDIT_A2.json --out-dir results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = (
    ("SmolLM3-3B|mech|vanilla_bf16", "SmolBf", "SmolLM3-3B bf16"),
    ("SmolLM3-3B|mech_fp32_l0.001|vanilla", "SmolFp", "SmolLM3-3B fp32"),
    ("Qwen3-4B|mech|vanilla_bf16", "QwenBf", "Qwen3-4B bf16"),
    ("Qwen3-4B|mech_fp32_l0.01|vanilla", "QwenFp", "Qwen3-4B fp32"),
)
POPS = {
    "per_arm_gate": ("Stored", "per-arm gates"),
    "common": ("Common", "common events"),
    "unique_query": ("Unique", "unique-query"),
    "first_mention": ("First", "first mention"),
    "repeat_mention": ("Repeat", "repeat mention"),
    "audit_rejected": ("Rejected", "rejected alternatives"),
    "audit_other": ("AuditOther", "other labeled events"),
}
KS = {40: "KForty", 8: "KEight"}
PREFIX = "NIcMVal"


def fnum(x, sign=True, latex=True):
    if x is None:
        return "---"
    if x < 0:
        value = f"{abs(x):.3f}"
        return f"\\ensuremath{{-}}{value}" if latex else f"-{value}"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def interval(x, latex=True):
    return f"\\pci{{{fnum(x['mean'], latex=latex)}}}{{{fnum(x['lo'], latex=latex)}}}{{{fnum(x['hi'], latex=latex)}}}"


def subinterval(x, latex=True):
    if not x:
        return "---"
    return f"[{fnum(x['lo'], latex=latex)}, {fnum(x['hi'], latex=latex)}]"


def sanitized(result):
    result = dict(result)
    lock = dict(result.get("lock") or {})
    lock.pop("artifacts", None)
    lock.pop("audit", None)
    lock["artifacts"] = "AICR artifact root (enclave only)"
    lock["audit"] = "W3.1 audit labels (enclave only)"
    result["lock"] = lock
    return result


def assert_public_text(text):
    forbidden = ("/work/", "/scratch/", "mimic_", "saharoy")
    hits = [x for x in forbidden if x in text]
    if hits:
        raise SystemExit(f"private path or identifier in generated output: {hits}")


def event_total(block, k, population):
    return sum(pair["ks"][str(k)]["populations"].get(population, {}).get("events", 0) for pair in block["pairs"])


def note_total(block, k, population):
    return sum(pair["ks"][str(k)]["populations"].get(population, {}).get("notes", 0) for pair in block["pairs"])


def generate(result):
    lines = [
        "%% GENERATED FILE -- scripts/dt016/paper_numbers.py; do not edit by hand.",
        "%% Source: DT-016 Amendment 2 aggregate audit. Intervals: note bootstrap, seed t, seed x shared-note.",
    ]
    macros = []
    for key, short, _ in ARMS:
        block = result["contrasts"][key]
        for k, kshort in KS.items():
            populations = block["ks"][str(k)]["populations"]
            for pop, (pshort, _) in POPS.items():
                if pop not in populations:
                    continue
                base = f"{PREFIX}{short}{kshort}{pshort}"
                metrics = populations[pop]["metrics"]
                if "normalized" in metrics:
                    n = metrics["normalized"]
                    for suffix, value in (("Mean", n["mean"]), ("Lo", n["lo"]), ("Hi", n["hi"])):
                        macros.append((base + suffix, fnum(value)))
                    for suffix, value in (("SeedLo", (n.get("seed_level") or {}).get("lo")),
                                          ("SeedHi", (n.get("seed_level") or {}).get("hi")),
                                          ("TwoLo", (n.get("two_level") or {}).get("lo")),
                                          ("TwoHi", (n.get("two_level") or {}).get("hi"))):
                        macros.append((base + suffix, fnum(value)))
                    macros.append((base + "Notes", str(n["n_notes"])))
                for metric, suffix in (("raw_ki_gain", "Raw"), ("ratio_of_sums", "Ros")):
                    if metric not in metrics:
                        continue
                    n = metrics[metric]
                    for s, value in ((suffix, n["mean"]), (suffix + "Lo", n["lo"]), (suffix + "Hi", n["hi"])):
                        macros.append((base + s, fnum(value)))
                    for s, value in ((suffix + "A", n.get("mean_A")), (suffix + "B", n.get("mean_B"))):
                        macros.append((base + s, fnum(value)))
                for metric, suffix in (("level_clean", "Clean"), ("level_corr", "Corr"), ("level_range", "Range"),
                                       ("level_ki", "Ki"), ("flip_from_donor", "Flip")):
                    if metric not in metrics:
                        continue
                    n = metrics[metric]
                    macros.append((base + suffix + "A", fnum(n.get("mean_A"))))
                    macros.append((base + suffix + "B", fnum(n.get("mean_B"))))
                if pop != "per_arm_gate":
                    macros.append((base + "Events", str(event_total(block, k, pop))))
                    macros.append((base + "PairNotes", str(note_total(block, k, pop))))
    for name, value in macros:
        if value == "---":
            continue
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return lines, macros


def generate_table(result):
    out = [
        "%% GENERATED FILE -- scripts/dt016/paper_numbers.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}ll ccc cc@{}}",
        "\\toprule",
        "Contrast & readout & normalized $\\Delta$ & raw nats & ratio of sums & seed-level & seed $\\times$ note \\\\",
        "\\midrule",
    ]
    for key, short, label in ARMS:
        block = result["contrasts"][key]
        for pop in ("per_arm_gate", "common", "unique_query"):
            p = block["ks"]["40"]["populations"][pop]
            n = p["metrics"]["normalized"]
            base = f"{PREFIX}{short}KForty{POPS[pop][0]}"
            raw = f"\\{base}Raw" if "raw_ki_gain" in p["metrics"] else "---"
            ros = f"\\{base}Ros" if "ratio_of_sums" in p["metrics"] else "---"
            cells = [
                label if pop == "per_arm_gate" else "", POPS[pop][1], interval(n), raw, ros,
                subinterval(n.get("seed_level")), subinterval(n.get("two_level")),
            ]
            out.append(" & ".join(cells) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out += ["\\end{tabular}", "\\end{adjustbox}"]
    return out


def generate_markdown(result):
    out = [
        "# DT-016 M4 audit — generated summary",
        "",
        "Source: `M4_AUDIT_A2.json` (Amendment 2). All contrasts are MISTILL − precision-matched CoT-KD at P2C, k = 40,",
        "note-clustered over three seed pairs. Intervals in the table are note-bootstrap, seed-level t, and seed × shared-note.",
        "Raw nats and ratio of sums are point contrasts on common events. No note or patient identifiers are included.",
        "",
        "| Contrast | readout | normalized Δ [note 95%] | seed-level 95% | seed × note 95% | raw nats | ratio of sums |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for key, _, label in ARMS:
        block = result["contrasts"][key]
        for pop in ("per_arm_gate", "common", "unique_query"):
            p = block["ks"]["40"]["populations"][pop]
            n = p["metrics"]["normalized"]
            raw = fnum(p["metrics"].get("raw_ki_gain", {}).get("mean"), latex=False) if "raw_ki_gain" in p["metrics"] else "—"
            ros = fnum(p["metrics"].get("ratio_of_sums", {}).get("mean"), latex=False) if "ratio_of_sums" in p["metrics"] else "—"
            out.append(f"| {label} | {POPS[pop][1]} | {fnum(n['mean'], latex=False)} [{fnum(n['lo'], latex=False)}, {fnum(n['hi'], latex=False)}] | "
                       f"{subinterval(n.get('seed_level'), latex=False)} | {subinterval(n.get('two_level'), latex=False)} | {raw} | {ros} |")
    out += [
        "",
        "Every headline contrast keeps its sign on common events and in raw nats and ratio of sums. The large SmolLM3 bf16",
        "contrast also remains large with one vote per decision query. The Qwen fp32 seed-level interval includes zero; its",
        "note and seed × shared-note intervals are reported beside it. SmolLM3 bf16 at k = 8 changes zero-exclusion verdict",
        "between per-arm and common gates; Qwen fp32 at k = 8 reverses sign. These are secondary outcomes, not hidden caveats.",
        "",
        "First-mention strata are sparse. Unique-query weighting preserves the main effect. Rejection labels apply only to Qwen",
        "event indices and are a small labeled sample, not population estimates.",
        "",
        "| Contrast | stratum | event–seed pairs | notes | normalized Δ [note 95%] |",
        "|---|---|---:|---:|---|",
    ]
    for key, _, label in ARMS:
        block = result["contrasts"][key]
        for pop in ("first_mention", "repeat_mention", "audit_rejected", "audit_other"):
            if pop not in block["ks"]["40"]["populations"]:
                continue
            n = block["ks"]["40"]["populations"][pop]["metrics"]["normalized"]
            out.append(f"| {label} | {POPS[pop][1]} | {event_total(block, 40, pop)} | {n['n_notes']} | "
                       f"{fnum(n['mean'], latex=False)} [{fnum(n['lo'], latex=False)}, {fnum(n['hi'], latex=False)}] |")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    source = Path(args.input)
    result = json.loads(source.read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    public = sanitized(result)
    text = json.dumps(public, indent=1, allow_nan=False) + "\n"
    assert_public_text(text)
    (out / "DT-016_M4_AUDIT.json").write_text(text)
    macro_lines, _ = generate(result)
    table_lines = generate_table(result)
    md_lines = generate_markdown(result)
    for content in ("\n".join(macro_lines) + "\n", "\n".join(table_lines) + "\n", "\n".join(md_lines) + "\n"):
        assert_public_text(content)
    (out / "numbers_dt016.tex").write_text("\n".join(macro_lines) + "\n")
    (out / "tab_dt016_m4.tex").write_text("\n".join(table_lines) + "\n")
    (out / "DT-016_M4_AUDIT.md").write_text("\n".join(md_lines) + "\n")
    print(f"wrote {out / 'DT-016_M4_AUDIT.json'}, numbers_dt016.tex, tab_dt016_m4.tex, DT-016_M4_AUDIT.md")


if __name__ == "__main__":
    main()
