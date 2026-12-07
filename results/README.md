# results/ — every reported result in the paper, with its provenance

Every reported result in the paper, with where it came from. Most files are the output of `scripts/paper_numbers.py` (with its companions
`scripts/paper_numbers_*.py`), the pipeline that writes the paper's numbers, tables
and figure data from the experiment artifacts; `numbers_manual*.tex`
hold the few the pipeline does not compute, each with its source. All of it is aggregate statistics: no note text, no reasoning-trace text,
no per-note values and no note identifiers (the artifacts they are computed from are under the MIMIC-IV data use
agreement and are not released).

| File | Contents |
|---|---|
| `numbers.json` | one entry per number: `macro` (the LaTeX macro the paper prints), `value`, `text` (as printed), `stat` (what the number is: a median over notes, a paired difference with its interval, a sign-test count, ...), `source` (the artifact file and reader it comes from), `section` (the table or passage that uses it), and `pending` / `na` flags |
| `numbers.tex` | the same numbers as the `\newcommand` macros the paper's LaTeX inputs |
| `numbers_manual*.tex` | the numbers the pipeline does not compute (e.g. counts read from an audit log): each macro with a comment naming its source file and line, and the artifact it was checked against (`numbers_manual.tex` main text, `_char` the characterization appendices, `_dist` the distillation appendices) |
| `tab_*.tex` | the generated tables: the main text's Tables 1–2 (`tab_main`, `tab_mech_main`) and the appendix tables built by the pipeline (`tab_mech` is Table 2 in full; `tab_faithfulness`, `tab_events`, `tab_heads`, `tab_paired`, `tab_ablate`, `tab_curve`, and `tab_fpsweep`, `tab_coverage`, `tab_retriever`, `tab_splithalf`, `tab_audit*`, `tab_keyabl`, `tab_nearmiss*`, `tab_evidence`, `tab_follow`, `tab_p2intact`, `tab_owntrace`, `tab_neutral`, `tab_second*`, `tab_suffix`) |
| `fig_data.json` | the data behind the generated figures (the ablation and learning-curve panels, and the residual-swap profiles) |

Every reported result in the paper is one of these macros (fixed settings such as the decoding temperature are written
in the text). To trace one: find it in `numbers.json` (by value, or by the
table it appears in via `section`) and `source` names the artifact and the reader in `scripts/` that computed it; if it
is a hand-sourced macro, its comment in `numbers_manual*.tex` names the source. `RESULTS_INDEX.md` at the repository root maps
each result identifier (R-C*, R-D*) to its paper location and scripts.

Artifact paths in `numbers.json` (each entry's `source`) are relative to the experiment root, the directory that
`MISTILL_DURABLE` names in the job scripts (`slurm/site-*.sh`).
