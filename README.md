# MISTILL

[![CI](https://github.com/deb-official/mistill/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/deb-official/mistill/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2606.06840-b31b1b.svg)](https://arxiv.org/abs/2606.06840)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25010693.svg)](https://doi.org/10.5281/zenodo.25010693)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Code for **Characterize Then Distill: Mechanistic Reasoning in Large Output Spaces**
(Debjyoti Saha Roy, [arXiv:2606.06840](https://arxiv.org/abs/2606.06840)).

Reasoning-trained language models can pick a document's few labels from thousands of candidates, zero-shot. The paper
asks which components make these choices, and whether a student can be taught where to look as well as what to write.
It studies clinical coding of MIMIC-IV discharge summaries with all 5,651 candidate ICD-10-CM codes in the prompt, where
each choice is one token: a region of the code list, a code within it, or the departure from a similar code named
earlier. Measuring each attention head's causal effect at those tokens finds a small, shared set of heads that is
necessary and sufficient on essentially every summary. **MISTILL** builds on this: besides the teacher's text, it
supervises where the student attends at the teacher's decision tokens.

This repository holds everything that produces the paper's numbers except the data, which are public but distributed by
PhysioNet under credentialed access (below): the instrument (event extraction, attention capture, attribution and exact
patching), the MISTILL objective and the baselines, the job scripts each run used, the pre-registrations and their
locks, the record of every run, and every reported number with its provenance.

## Data: public, under credentialed access

The experiments use **MIMIC-IV** (the ICD-10 codes) and its **MIMIC-IV-Note** module (the discharge summaries). Both are
public datasets: PhysioNet gives them to any researcher who becomes a credentialed user and signs the data use
agreement.

To get access:

1. Create a PhysioNet account and apply to become a credentialed user: https://physionet.org/settings/credentialing/
   (the MIMIC team's step-by-step guide: https://mimic.mit.edu/docs/gettingstarted/).
2. Complete the required training, the CITI course "Data or Specimens Only Research":
   https://physionet.org/about/citi-course/
3. Sign the data use agreement (PhysioNet Credentialed Health Data Use Agreement 1.5.0) on each dataset page, then
   download
   - MIMIC-IV v2.2: https://physionet.org/content/mimiciv/2.2/
   - MIMIC-IV-Note v2.2: https://physionet.org/content/mimic-iv-note/2.2/

We use the preprocessed ICD-10 release and splits of Edin et al. (SIGIR 2023), which their public code rebuilds from
these two releases: https://github.com/JoakimEdin/medical-coding-reproducibility (`prepare_data/prepare_mimiciv.py`; the
split assignment ships as `files/data/mimiciv_icd10/mimiciv_icd10_split.feather`). It has 122,279 discharge summaries
from 65,659 patients, split 89,099 / 13,378 / 19,802 (train / validation / test); our inventory is its 5,651 ICD-10-CM
diagnosis codes.

ICD coding on MIMIC-III and MIMIC-IV is the usual clinical NLP testbed for multi-label classification over a large
label space (Mullenbach et al., NAACL 2018; Vu et al., IJCAI 2020; Huang et al., ClinicalNLP 2022; Edin et al., SIGIR
2023), and ICD-10 coding on MIMIC-IV has been proposed as a benchmark for extreme multi-label classification (Nguyen et
al., 2023, arXiv:2304.13998). The later experiments also use public datasets: MuSiQue-Ans, EURLEX57K, BigCodeBench,
KodCode, CodiEsp, and the MDACE evidence annotations (whose notes are MIMIC-III).

## What is here

| Path | Contents |
|---|---|
| `src/mistill/` | the library: event extraction, attention capture, attribution and exact patching, the MISTILL objective and the baselines' objectives, attention targets, metrics, and one module per task in `tasks/` |
| `scripts/` | every entry point: trace generation, head discovery (attribution, necessity, knock-in, read side, prose locus), distillation training and evaluation, the readers that turn artifacts into statistics, and `paper_numbers.py` with its companions (`paper_numbers_*.py`), which write every number, table and figure datum in the paper; the later campaigns have their own folders (`scripts/dt0NN/`, `scripts/rebuttal/`), most with a README |
| `slurm/` | the job scripts each run used, and the site files they source (`site-aicr.sh`, `site-explorer.sh` for the two Slurm clusters, `site-lambda.sh` for rented boxes) |
| `tests/` | unit tests (CPU) for the instrument, the objectives, the readers and the pre-registered rules |
| `PLAN/` | one plan per campaign (`CHARACTERIZATION.md`, then `DT-000` to `DT-010`): what each experiment tests, its pre-registered reading, every amendment, and the measured result; `PLAN/locks/` holds the pre-registration locks (see its README) |
| `WALKTHROUGH/` | the paper-facing record of both halves (characterization, distillation): the setup, what was measured, why each statistic means what the paper says, and the full tables |
| `RESULTS_INDEX.md` | one row per result id cited in the paper (R-C1 to R-C15, R-D0 to R-D60): paper location, plan and walkthrough section, artifact keys, and the script that produces it |
| `results/` | every reported result in the paper, with its provenance: the numbers pipeline's output (`numbers.json`: each number's value, the statistic it is and the artifact it was computed from), the generated tables and figure data, and the hand-sourced macros with their sources; aggregate statistics only (see `results/README.md`) |

The paper's reproducibility appendix gives, for each result id, the command, configuration, seeds, compute, expected
artifact and tolerance; `RESULTS_INDEX.md` is the same map in table form. **To check any number in the paper without
access to the data**, look it up in `results/numbers.json`: each entry names the statistic and the artifact and script
behind it.

## What is not here, and why

- **Data.** Not redistributed, as the data use agreement requires; obtain MIMIC-IV and MIMIC-IV-Note from PhysioNet as
  described above. No note text, reasoning-trace text or per-note labels appear in this repository.
- **Run artifacts** (teacher traces, per-note attribution and knock-in outputs, checkpoints) derive from the notes and
  fall under the same agreement.
- **The run-by-run logbook** is kept privately for the same reason: it records per-note details. `PLAN/` and
  `WALKTHROUGH/` carry every result, and `RESULTS_INDEX.md` and `results/numbers.json` name the script and the artifact
  behind each number.
- **Site values.** Cluster project paths, accounts and host names are not in the repository. The job scripts read them
  from the environment: copy `slurm/site.example.sh` to `slurm/site.local.sh` (ignored by git) and fill it in.

## Reproducing

1. Environment: Python 3.11; `requirements.lock.cluster.txt` pins the training and analysis stack (PyTorch 2.11,
   Transformers 5.16); generation uses vLLM 0.29 and the on-policy baselines TRL 1.13.0.
2. Models: the public Hugging Face checkpoints at the revisions listed in the paper's model appendix (teacher
   Qwen3-14B; students Qwen3-4B and SmolLM3-3B; LAS simulator Qwen3-1.7B; retriever encoder gte-large).
3. Data: obtain MIMIC-IV and MIMIC-IV-Note v2.2 (above) and build Edin et al.'s ICD-10 release and splits with their
   code. The corpus builders read it as one CSV, one row per discharge summary, with the columns `note_id`,
   `subject_id`, `text`, `icd10_diag`, `num_words` and `split` (the `--csv` input of `scripts/build_mimic_trace_set_v2.py`
   and `scripts/build_dt_corpus.py`); then build the corpora with `scripts/build_dt_corpus.py` and
   `scripts/build_mimic_shortlist_set.py` (reproducibility appendix, R-D0).
4. Each result id's command is in the reproducibility appendix; `scripts/paper_numbers.py` then regenerates the paper's
   macros and tables from the artifacts (compare with `results/`), and reports any number it cannot compute as pending
   rather than guessing it.

Reruns reproduce the reported statistics within the stated intervals but not bit-exactly: decoding is stochastic and
some GPU kernels are nondeterministic.

## Pre-registration

Every comparison on test data was fixed before the test was scored: the campaign's plan in `PLAN/` states the reading,
and a lock in `PLAN/locks/` records the outcome rules, the thresholds and the sha256 of the code it runs. Development
before this repository was made public happened in a private repository whose history also holds the logbook, so the
commit ids in the locks refer to that history; `PLAN/locks/README.md` lists the locked files whose bytes differ here
(site values only), those that changed after or between their locks, and how.

## Tests and continuous integration

Every push to `main` and every pull request runs `.github/workflows/ci.yml`, as does a weekly scheduled run (details
in `scripts/ci/README.md`):

- **the tests** (`python -m pytest`) on the cluster environment's versions (CPU build, every package pinned by
  hash), with the Qwen3 tokenizer the paper used, fetched at its pinned revision and checked by sha256;
- **the pre-registration locks**: the sha256 of every file a lock records or cites, and of every lock, is recomputed
  against `PLAN/locks/integrity.json`, so a change to code that a locked comparison ran fails the build;
- **the repository's hygiene**: no data, run artifacts, note identifiers, keys or tokens, or personal paths;
- **static checks**: ruff and shellcheck (errors only), bash syntax, and a lint and security audit of the workflows.

The workflows' actions are pinned to commit SHAs and kept current by Dependabot; CodeQL and OpenSSF Scorecard scan
the repository.

## Citation

```bibtex
@article{saharoy2026characterize,
  title   = {Characterize Then Distill: Mechanistic Reasoning in Large Output Spaces},
  author  = {Saha Roy, Debjyoti},
  journal = {arXiv preprint arXiv:2606.06840},
  year    = {2026}
}
```

To cite the code itself, use its archive on Zenodo: [10.5281/zenodo.25010693](https://doi.org/10.5281/zenodo.25010693)
stands for every release and resolves to the latest, and each release also has a DOI of its own.

## License

Apache License 2.0 (`LICENSE`). Two pieces of third-party code keep their own licences; `NOTICE` lists them.
