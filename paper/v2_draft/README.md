# paper/v2_draft: manuscript kit for BanglaHateML v2

Start with **`RESULTS_BRIEF.md`**. It covers the story, the claims and how strong each one is,
the v1 claims that no longer hold, Methods facts read from the final code, known issues,
limitations, an outline and the reference problems.

| File | What it is |
|---|---|
| `RESULTS_BRIEF.md` | The writing brief. Read first. |
| `main.tex` | IEEEtran skeleton. Every table and figure is wired in; draft sentences use live macros; `% TODO` / `% NOTE` comments mark what to write and what to avoid. |
| `numbers.tex`, `numbers.json` | Every reported number as a LaTeX macro (`\vBlpUncRawOfficialOnecMean` → 0.7135) and as JSON with its source file. **Generated: do not edit.** |
| `tables/*.tex` | 13 generated booktabs tables (`\input{tables/tab_….tex}`). **Generated.** |
| `figures/*.pdf, *.png` | 5 generated figures (vector PDF for the paper, 300-dpi PNG for slides). **Generated.** |
| `stats/*.csv` | Every statistic behind the tables: means/SDs, matched t-tests, pooled bootstrap, noise floor, per-class F1, decompositions, LLM ladder. **Generated.** |
| `references_v2.bib` | Bibliography. Each entry has a VERIFY/TODO note on the line above it. |
| `assets_preview.tex` | Typesets all tables and figures on a few pages, for checking. |

## Build

```bash
cd paper/v2_draft
B=/tmp/build; mkdir -p $B                      # keep build files out of the repo
pdflatex -output-directory=$B main.tex
(cd $B && BIBINPUTS=$OLDPWD: bibtex main)
pdflatex -output-directory=$B main.tex && pdflatex -output-directory=$B main.tex
```

On Overleaf, upload this folder as is (main document: `main.tex`).

## Regenerate after new experiments

```bash
python analysis/build_manuscript_assets.py --data_dir <BLP data dir> --n_boot 2000   # tables, stats, numbers
python analysis/make_figures.py                                                     # figures
```

The text updates through the macros. Check the brief again if a claim's direction changes.

## Rules for writing

* Use a macro wherever one exists. If you have to type a number, add a `% src:` comment with the file it comes from.
* Compare methods with the **matched-decoding** tests in `stats/blp_ttests_matched.csv`, never with
  `results/v2/nb1/results_nb1/ttests_nb1.csv`.
* State every Official-1C difference against the retraining noise floor (`\vNoiseFloorOneCMaxAbs`).
* Do not report the original NB3 plausibility numbers (`\vBhxPlausProvisional…`; use `tab:plausibility`) or the QLoRA L1/L2 rows (brief §5).
* Double-blind: the author block is anonymous. This repository is public, and its contents
  (Kaggle usernames, Drive paths) can de-anonymise the paper. Do not link to it in the submission.
