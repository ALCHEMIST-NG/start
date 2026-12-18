# BanglaHateML v2: validated experiment outputs

These are the outputs of the four final Kaggle notebooks, downloaded with
`kaggle kernels output` on 2026-12-18. Model checkpoints (`*.pt`, checkpoint
zips, QLoRA adapter weights) are left out because of their size. They are still
on Kaggle. Everything else is here unchanged.

| Folder | Kaggle kernel (owner/slug, id) | What it ran | Runtime (T4) |
|---|---|---|---|
| `nb1/` | `adityaroy2004/nb1-resume`, id 153024221 (title *NB1_Resume*) | BLP-2025 Subtask 1C, BanglaBERT: 5 methods × 3 seeds (42, 1337, 2024), plus 3 seed-42 diagnostics (buggy v1 focal + CLS, CE + mean pool, fixed focal β=0.5). Also paired t-tests. | 4,165 s (resume session) |
| `nb2/` | `adityaroy2004/nb2-resume`, id 153028145 (title *NB2_RESUME*) | λ sweep (0–5), constant schedule, severe-term variants (0v/2v), XLM-R-base backbone (none vs EG-sem × 3 seeds), ERASER faithfulness (seed 42) | 6,845 s (resume session) |
| `nb3/` | `nahidgazi/nb3-banhateml`, id 152861351 | BANHADEX multi-label transfer: 3 methods × 3 seeds, plus rationale plausibility (seed 42) | 11,625 s |
| `nb4/` | `nahidgazi/nb4-banhateml`, id 152862009 | LLM decoding ladder L0/L1/L2a/L2b on a 1,000-item stratified slice: TigerLLM-1B-it 5-shot, Qwen2.5-3B-Instruct 5-shot, TigerLLM-1B QLoRA | 15,808 s |
| `nb6/` | `nahidgazi/nb6-qlora-rescore` | Re-scores the NB4 QLoRA adapter at L1/L2a/L2b with prompt and answer tokenized separately (as in training); also re-runs NB4's original scoring in the same environment for a like-for-like comparison | GPU T4 |
| `nb5/` | `nahidgazi/nb5-lowdata` | Low-data runs: 5/10/25% Type-stratified train subsets x 3 seeds x {unconstrained, additive_v1, entropy_gated_semantic} | 7,052 s (training) |

All four kernels are private, ran on a T4 and use the dataset
`adityaroy2004/banglahateml-v2-data`. The exact notebook sources that produced
these files are in `../../notebooks/kaggle_final/` with their `kernel-metadata.json`.

## How the two "resume" kernels were built

`nb1-resume` and `nb2-resume` import the finished runs from Version 1 of their
parent kernels (`adityaroy2004/nb1-blp6-core-consistency-ipynb` and
`adityaroy2004/nb2-ablations-backbone2-eraser-ipynb`). They skip those runs and
train only the runs that were still missing. The resume code adds `trim_batch`,
which trims padding per batch. Results are mathematically equivalent, but not
bit-identical, to untrimmed training. Runs trained this way:

* NB1: `entropy_gated_semantic_seed2024`, `cross_task_conditioned_seed{42,1337,2024}`
* NB2: `xlmr_entropy_gated_semantic_s{42,1337,2024}`

All other runs come from the parent kernels' Version 1.

## Validation status (2026-12-18)

Run `analysis/validation/validate_nb12.py` and `validate_nb34.py`. Saved output
is in `analysis/validation/reports/`. **No problems found.**

* Every metric in every JSON/CSV was recomputed from the saved logits (`*.npz`)
  or prediction CSVs. Max difference: 0.
* Labels stored in every npz and prediction CSV match `test.csv` / `dev.csv` /
  `banhadex_test.json`, row by row.
* Summary CSVs, per-run JSONs and the printed log lines all agree.
* NB1 t-tests recompute (max diff 1.7e-16), and best-epoch/early-stop records are consistent.
* Temperatures and ECE (raw and calibrated) recompute exactly.
* NB4: unparseable L0 outputs fall back to the all-None tuple. L2a keeps the L1
  Type on every row and only repairs Target/Severity.

Some things cannot be re-derived from these files:

* NB2 `cal_legal_argmax`: dev logits were not saved for the ablation runs, so
  the calibration temperature cannot be refitted. The reported values are within
  0.005 of the uncalibrated legal argmax and have 0 violations.
* ERASER (NB2) and plausibility (NB3) are saved only as aggregates. They were
  checked for internal consistency only (AOPC = mean over k; comprehensiveness
  rises and sufficiency falls with k).
* NB3 plausibility uses a subword-vs-word token match (see
  `paper/v2_draft/RESULTS_BRIEF.md`, "Known issues"). Treat those numbers as
  provisional.

## File guide

* `nb1/results_nb1/all_runs_nb1.csv`: one row per run × decoding (`raw`,
  `repaired`, `cal_legal_argmax`).
* `nb1/results_nb1/npz/<run>.npz`: dev/test logits and labels
  (`test_lt/lg/ls` = Type/Target/Severity logits, `test_yt/yg/ys` = labels).
* `nb1/results_nb1/ttests_nb1.csv`: paired t-tests over 3 seeds, as produced by
  the notebook. See the brief for the matched-decoding re-analysis.
* `nb2/results_nb2/ablations_nb2.csv`, `xlmr_runs_nb2.csv`, `eraser_v2_results.json`.
* `nb3/results_nb3/banhadex_runs_nb3.csv`, `ml_*_test_logits.npz`
  (`zh/zc/zt` = hateful/category/target logits), `banhadex_plausibility_nb3.json`.
* `nb4/results_nb4/llm_v2_summary.{csv,json}`, `predictions/<model>__<level>.csv`
  (`raw_output` is cut at 200 characters). Comments are referenced by `id` only; no dataset
  comment text is stored. `raw_output` does hold model-generated Bengali text: TigerLLM
  often continues the prompt with invented "Comment: …" lines, some of them offensive.
* `*/…log`: Kaggle stdout/stderr logs (JSON lines).
