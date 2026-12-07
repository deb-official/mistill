"""Build synthetic clinical vignette prompts for the API pilot.

MIMIC-IV text must not be sent to any external API (PhysioNet DUA). These vignettes are
entirely hand-authored fiction, and their candidate code lists are built from the public
ICD-10-CM tree (via simple_icd_10_cm) — zero MIMIC derivation. They mirror the paper's
running example (Fig. 2: HFrEF + cardiorenal) so the API pilot probes the exact case the
paper argues from.

Deterministic: seeded distractor sampling, fixed vignettes.
"""
import json, random, sys
from pathlib import Path
import simple_icd_10_cm as cm

SEED = 0
N_CANDIDATES = 120
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/pilot")
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

VIGNETTES = [
    dict(
        vid="vig1_cardiorenal",
        text=(
            "68-year-old male with long-standing hypertension, stage 3 chronic kidney "
            "disease (baseline creatinine 1.4), and known chronic systolic heart failure, "
            "presenting with two weeks of progressively worsening dyspnea on exertion, "
            "orthopnea requiring three pillows, and bilateral leg edema. He denies fever, "
            "cough, or chest pain. Exam shows elevated JVP, bibasilar crackles, and 2+ "
            "pitting edema to the knees. Echocardiogram shows EF 35%, unchanged septal "
            "hypertrophy, no significant valvular disease. Chest x-ray shows mild pulmonary "
            "vascular congestion without focal consolidation. Creatinine is elevated to 1.9 "
            "from baseline, felt to reflect cardiorenal physiology in the setting of "
            "decompensated heart failure rather than a primary renal insult; urinalysis is "
            "bland. Also noted: dyslipidemia on statin therapy. He is diuresed with IV "
            "furosemide with good urine output and symptomatic improvement, and discharged "
            "on an optimized guideline-directed regimen."
        ),
        gold=["I50.23", "I13.0", "N18.30", "E78.5"],
        near_miss=[
            "I50.22", "I50.21", "I50.9",          # chronicity / specificity of systolic HF
            "I50.33", "I50.30",                     # diastolic — ruled out by EF 35%
            "J81.0", "I42.9", "J18.9", "J44.1",   # flash edema / cardiomyopathy / pneumonia / COPD
            "N17.9",                                # primary AKI vs cardiorenal on CKD
            "I11.0", "I12.0", "I10",               # hypertensive-disease combination coding
        ],
    ),
    dict(
        vid="vig2_pancreatitis",
        text=(
            "45-year-old female presenting with one day of severe epigastric pain radiating "
            "to the back, with nausea and repeated vomiting. She reports drinking roughly a "
            "pint of vodka daily for the past decade and has been unable to cut down despite "
            "two prior detox admissions. Lipase is 1,850 (more than three times the upper "
            "limit of normal). Right upper quadrant ultrasound shows no gallstones, no "
            "gallbladder wall thickening, and a common bile duct of normal caliber. "
            "Triglycerides are normal. She is dry on exam with tachycardia and orthostasis, "
            "improving with aggressive IV fluid resuscitation. CT shows interstitial "
            "pancreatic edema without necrosis or peripancreatic collection. Pain is "
            "controlled, diet is advanced, and she is counseled on alcohol cessation with "
            "social work follow-up arranged."
        ),
        gold=["K85.20", "F10.20", "E86.0"],
        near_miss=[
            "K85.10", "K85.90", "K85.21",          # etiology / necrosis specificity of acute panc
            "K86.0", "K86.1",                        # chronic pancreatitis
            "K80.20", "K81.0", "K80.50",           # biliary near-misses — ruled out by US
            "F10.10", "F10.229", "F10.239",        # abuse vs dependence vs intox/withdrawal
            "E86.1", "E87.1",                        # volume/electrolyte specificity
        ],
    ),
]

# validate every hand-chosen code against the public tree
for v in VIGNETTES:
    for c in v["gold"] + v["near_miss"]:
        assert cm.is_valid_item(c), f"{v['vid']}: invalid code {c}"

# distractor pool: leaf codes from the public tree, outside gold/near-miss categories
leaves = [c for c in cm.get_all_codes(with_dots=True) if cm.is_leaf(c) and "." in c]
print(f"public leaf-code pool: {len(leaves):,}")

TASK = ("You are an expert medical coder. From the candidate ICD-10-CM codes listed "
        "below, assign ALL codes supported by this clinical summary. Think step by "
        "step, then give your final answer as a comma-separated list of codes.")

records = []
for v in VIGNETTES:
    gold, nm = v["gold"], v["near_miss"]
    excl_cats = {c.split(".")[0] for c in gold + nm}
    pool = [c for c in leaves if c.split(".")[0] not in excl_cats]
    distractors = rng.sample(pool, N_CANDIDATES - len(gold) - len(nm))
    candidates = gold + nm + distractors
    rng.shuffle(candidates)
    cand_block = "\n".join(f"{c} — {cm.get_description(c)}" for c in candidates)
    prompt = (f"{TASK}\n\n=== CLINICAL SUMMARY ===\n{v['text']}\n\n"
              f"=== CANDIDATE CODES ({len(candidates)}) ===\n{cand_block}\n\nFinal answer:")
    (out_dir / f"{v['vid']}.txt").write_text(prompt)
    records.append(dict(vid=v["vid"], gold=gold, near_miss=nm,
                        n_candidates=len(candidates), prompt_chars=len(prompt)))
    print(f"  {v['vid']}: gold={len(gold)} near-miss={len(nm)} prompt≈{len(prompt)//4:,} tokens")

with open(out_dir / "pilot_manifest.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(records)} prompts to {out_dir}")
