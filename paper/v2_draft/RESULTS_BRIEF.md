# BanglaHateML v2: results brief for writing the manuscript

Date: 2026-12-18. Everything below comes from the validated Kaggle outputs in
`results/v2/` (see `results/v2/README.md`), processed by
`analysis/build_manuscript_assets.py` and `analysis/make_figures.py`.
Every number has a key in `numbers.json` and a LaTeX macro in `numbers.tex`
(`\input{numbers.tex}`, then e.g. `\vBlpUncRawOfficialOnecMean` → 0.7135). If you
re-run the experiments, re-run the two scripts and the paper updates itself.

---

## 1. The v2 story in one paragraph

With a correct training recipe, an unconstrained multi-task BanglaBERT already breaks
the rule "Type = None ⇒ Target = None and Severity = Little to None" on only 1.38% of
BLP-2025 test comments, not 5.12% as in v1. The v1 baseline was weakened by a focal-loss
bug. Training-time consistency losses cut that rate further (to 0.05–0.60%), and the
higher the loss weight, the fewer the violations. But they **do not improve the official
score** (all differences are within run-to-run noise), and they **consistently lower
joint exact match** by 1.0–2.8 points. The cause is that they push benign comments
towards a hateful Type. A free decoding step does better than any of the losses: rule
repair, or a calibrated argmax over the 76 legal tuples. It removes every violation and
keeps the best exact match. The same pattern holds for a second backbone (XLM-R) and a
second, multi-label dataset (BANHADEX). Small generative LLMs (1–3B) are far below the
fine-tuned encoder. Half of the LLM settings score below the all-None baseline on the official
metric, and the rest beat it by at most 0.04. Constrained decoding makes their output valid, but not accurate.

This is a solid **negative / analysis result**. Do not frame the paper as "consistency
loss improves hate-speech detection". Two framings fit the data:

* **A (chosen for the QPAIN draft, `main.tex`): "Train it or decode it?" — final title: "Train It or Decode It? Enforcing Label Consistency in Multi-Task Bengali Hate Speech Detection".**
  Main claims: C1–C5, C4b and C6b below.
* **B: "Consistency losses trade benign precision for hate recall."** Lead with
  Table `tab:exact_decomp`. Hate recall +2.9 to +5.4 pp, benign specificity −2.4 to −5.4 pp.
  Present the losses as a knob for moderation settings that prefer recall. This is
  honest, but weaker, because a threshold on P(Type = None) could probably do the same
  (not tested: see §6).

## 2. Main claims and their evidence

| # | Claim (what the paper can say) | Evidence | Strength |
|---|---|---|---|
| C1 | A correct recipe nearly removes the problem: unconstrained CVR is 1.38% ± 0.27 (3 seeds). The v1 recipe (weights inside p_t, γ=2, [CLS], no MSD) is far worse: 1C 0.4730 vs 0.7083 at seed 42. | `tab:blp_main`, `tab:diagnostics` | Strong (exact recomputation) |
| C2 | Consistency losses lower raw CVR. Additive −1.33 pp (p=0.016), EG −0.78 pp (p=0.029), exact-semantic −1.14 pp (p=0.073). CVR falls monotonically with λ (Spearman ρ = −1.0, 7 values). | `tab:blp_stats`, `tab:ablations`, `fig_lambda_sweep` | Strong |
| C3 | They do not raise Official 1C or average macro-F1. Δ1C between −0.0046 and −0.0020, all t-test p > 0.27. Re-training one configuration moved 1C by up to 0.0043. Note: the pooled bootstrap CIs for Δ1C lie *below* zero (additive [−0.0063, −0.0029], EG [−0.0035, −0.0003]), so test-set noise alone does not explain them, but they are inside the retraining noise. Write "no gain, possibly a small loss", not "no difference". | `tab:blp_stats`, `tab:noise_floor`, `stats/blp_bootstrap_pooled.csv` | Strong (as a null result, n = 3 seeds) |
| C4 | They lower joint exact match under every decoding: −1.0 to −2.8 pp, negative in all 3 seeds for all 4 losses, bootstrap CIs exclude 0. The loss comes from benign comments (exact on benign −1.7 to −4.2 pp), while exact on hateful comments is unchanged. Higher λ lowers exact match (ρ = −0.89). | `tab:blp_stats`, `tab:exact_decomp`, `fig_consistency_tradeoff`, `fig_lambda_sweep` | Strong for additive and exact-semantic (beyond noise floor 0.65 pp). Moderate for EG (−0.99 pp). |
| C4b | The losses act as a threshold shift. Adding one constant δ to the unconstrained model's Type=None logit, tuned on dev to match each loss's hate recall, reproduces its test exact match to within 0.0018 and Official 1C to within 0.0013 (all paired p > 0.4); the shifted model even has slightly higher macro-F1. | `tab:threshold`, `stats/blp_threshold_matched_per_seed.csv` | Strong (3 seeds × 4 losses, no test tuning) |
| C5 | Decoding-time consistency is free and better. Rule repair on the unconstrained model: 1C 0.7143, exact 0.5567, CVR 0. Calibrated legal argmax: 0.7136 / 0.5540 / 0, and ECE 0.037 → 0.023. Every loss-trained model, under any decoding, has lower exact match than unconstrained + repair. | `tab:blp_main`, `tab:blp_stats` (mixed rows in `stats/blp_ttests_matched.csv`) | Strong |
| C6 | It generalises. XLM-R: EG lowers 1C (−0.0073, p = 0.005) and exact (−2.5 pp, p = 0.001) and halves CVR (1.67% → 0.82%). BANHADEX: EG lowers exact (−2.2 pp, p = 0.018), and the multi-label rule is almost never broken anyway (unconstrained CVR 0.17%). | `tab:xlmr`, `tab:banhadex` | Strong |
| C6b | It holds with little data (NB5: 5/10/25% Type-stratified subsets × 3 seeds, additive and EG). Smaller training sets make the unconstrained model break the rule *less* (CVR 1.38% full → 1.16% at 25% → 0.11% at 10% → 0.00% at 5%). The losses still lower exact match (5%: additive −1.99 pp, p = 0.043; EG −1.81 pp, p = 0.008; 10%: −1.77 / −1.41 pp) and never raise 1C significantly (EG −0.0020 at 5%, p = 0.026). The threshold-matched unconstrained model reproduces each loss's exact match to within 0.0035 at every size. | `tab:lowdata`, `stats/lowdata_ttests.csv`, `stats/lowdata_threshold_matched_per_seed.csv` | Strong at 5% and 10%; at 25% the exact-match drop is not significant (p ≈ 0.4–0.5). |
| C7 | Faithfulness: EG raises ERASER comprehensiveness on the Type head (AOPC +8.4% attention, +11.3% G×I) but also worsens sufficiency (0.106 → 0.112, 0.095 → 0.104). Target/Severity heads change little (|Δ| ≤ 0.006). Plausibility on BANHADEX (rescored, word level): G×I finds the gold words well above chance (F1 0.401 unconstrained / 0.406 EG vs random 0.247), attention less so (0.316 / 0.311 vs 0.245). EG does not change plausibility (ΔF1 +0.006 [−0.012, +0.023] G×I; −0.004 [−0.026, +0.016] attention). | `tab:eraser`, `fig_eraser_type`, `tab:plausibility` | Weak: one seed, one checkpoint pair, no CI for ERASER. Report as "mixed" (faithfulness) and "no change" (plausibility). |
| C8 | Small LLMs are far below the encoder on the 1,000-comment slice. Best LLM 1C 0.648 (QLoRA, free generation) vs BanglaBERT 0.709 and all-None 0.608. 6 of 12 LLM settings are below all-None. Qwen2.5-3B answers all-None on 86.9% of comments. Rule-constrained decoding (L2a/L2b) guarantees CVR = 0 by construction, but accuracy does not improve. Schema-constrained decoding (L1) *raises* TigerLLM's CVR to 9.7%. | `tab:llm`, `fig_llm_ladder`, `stats/llm_all_none_share.csv` | Strong for prompted models. QLoRA L1/L2 rows: re-scored in NB6 with the training tokenization (1C 0.501 / 0.501 / 0.638; still below L0 0.648), used in `tab:llm` with a dagger. |

### Statistics to report (already computed)

* Paired t-tests across seeds with **matched decoding**: `stats/blp_ttests_matched.csv`.
  With df = 2 these are weak. Say so, and pair them with the bootstrap.
* Paired item-level bootstrap (2,000 resamples, seeds averaged inside each resample):
  `stats/blp_bootstrap_pooled.csv`. It captures test-set noise only, not seed noise.
* Noise floor: the same configuration and seed trained twice (NB1 vs NB2) differs by up to
  0.0043 in 1C and 0.65 pp in exact match (`tab:noise_floor`). Use it to temper
  every 1C difference.
* **Do not reuse `results/v2/nb1/results_nb1/ttests_nb1.csv` as is.** It compares every
  decoding against *raw* unconstrained. The "significant" CVR reductions it reports for
  `cal_legal_argmax` only reflect that post-processing sets CVR to 0.

## 3. v1 manuscript claims vs v2 evidence

The v1 paper is `Overleaf v284/main.tex` on Drive. Every headline claim in v1 has to change.

| v1 claim | v2 status |
|---|---|
| ">5% of baseline predictions violate the rule" (5.12%, 522 instances) | **Contradicted.** 1.38% (140 of 10,200) with a fixed recipe. The 5.12% came from a weak baseline (focal-loss bug). |
| Consistency loss raises Official 1C by +0.0219 (0.6487 → 0.6706, p = 0.0041) | **Contradicted.** Δ = −0.0020 (EG) to −0.0046 (additive), not significant. Baselines in v2 are about 0.71, not 0.65. |
| Joint training beats the post-hoc rule filter (0.6706 vs 0.6585, p = 0.0167) | **Reversed.** Unconstrained + rule repair (0.7143) ≥ every loss-trained model. |
| Target F1 +0.0250 (p = 0.0062) | **Not reproduced.** Target macro-F1 0.5738 (unc) vs 0.5744 (EG), 0.5717 (additive). |
| CVR → 0.003% (99.9% eliminated) | **Partly.** The additive loss reaches 0.05%, EG 0.60%. Decoding reaches 0% for any model. |
| +12.4% ERASER AOPC; exp4 best sufficiency 0.0745 | **Different evidence.** Comprehensiveness AOPC +8–11% on the Type head, but sufficiency gets worse. One seed. The exp3/exp4 rationale-decoder models do not exist in v2. |
| 2,000 human-verified Bengali explanations, LSTM rationale decoder (exp3/exp4) | **Not in v2.** Drop it, or keep it only as a dataset contribution backed by its own documentation. BANHADEX's human explanations are used instead (word-level plausibility, `tab:plausibility`). |
| Grammar-constrained TigerLLM: 100% schema, 5.60% CVR | **Replaced.** L1 schema-constrained TigerLLM: 100% schema, 9.7% CVR. Type-first rule decoding (L2a): 0% by construction. TituLM and BanglaLLaMA are not in v2. Qwen2.5-3B and QLoRA-TigerLLM are new. |
| 5-class taxonomy (Profane merged into Abusive, Sexism renamed Gender Hate) | **Changed.** v2 keeps the official 6 Type classes. 5-class numbers are in `stats/blp_main_mean_std.csv` (`official_1c_5cls`) for comparison only. |
| Training: CLS pooling, γ = 2, inverse-frequency α, batch 16, lr 2e-5, 10 epochs, λ 0.01→1 over 10 epochs | **Changed.** See §4. |
| Majority baseline 1C 0.6072 | **Confirmed** (all-None: 0.6072). |
| BLP-2025 leaderboard 1st place 0.7392 | **Unverified.** Check against the BLP-2025 overview paper before citing. |

## 4. Facts for the Methods section (read from the final Kaggle code)

**Data.** BLP-2025 Subtask 1C (BanglaMultiHate) splits as released:
35,522 / 5,024 / 10,200 comments. All 6 Type classes are kept. No gold tuple breaks the rule in
any split (`tab:data`). The rule is one-directional: 1,236 training comments are hateful
but have Target = None. 75 of the 76 legal tuples occur in training. The LLM experiments and
ERASER use a 1,000-comment test slice stratified by Type (`v2_stratified_1000_ids.csv`;
None 564, Abusive 227, Political 120, Profane 69, Religious 17, Sexism 3).

**Encoder model (NB1/NB2).** `csebuetnlp/banglabert`, max length 256, masked mean pooling.
Three heads: Linear(768→256) + ReLU + multi-sample dropout (5 samples, p = 0.3) + Linear.
Cross-task variant: softmax(Type) is concatenated to the pooled vector for the Target and
Severity heads. It is trained with the EG loss, so it is "EG + conditioning".

**Classification loss.** Focal loss with γ = 1.5. p_t comes from the *unweighted* cross-entropy.
The class weights are (N / (K·n_c))^β with β = 0.25, normalised to mean 1, and they multiply
the per-example loss. The v1 bug: weights also entered p_t, with β = 1 and γ = 2.

**Consistency losses** (π = P(Type=None), τ = P(Target=None), σ = P(Sev=Little), ς = P(Sev=Severe)):
* additive (v1): π[(1−τ) + (1−σ) + 2ς]
* exact semantic: −log(1 − π(1 − τσ))
* entropy-gated (EG): g = sigmoid(4·(H_type − (H_tgt + H_sev)/2)), detached, with H the
  normalised entropy. Loss = (1−g)·[−log(1 − sg(π)(1 − τσ))] + g·[−log(1 − π(1 − sg(τσ)))].
  When Type is the more confident head, the gradient goes to Target/Severity, otherwise to Type.

**λ schedule.** λ_e = 0.01 + (λ_max − 0.01)·e/7 for epoch e = 0..7, with λ_max = 1.
Ablation: λ_max ∈ {0, 0.1, 0.25, 0.5, 1, 2, 5} and constant λ = 1.

**Optimisation.** AdamW (weight decay 0.01). lr 3e-5 for the encoder, 1e-4 for the heads.
Batch 32. Linear warm-up over 10% of steps. Gradient clipping 1.0. Mixed precision.
At most 8 epochs, early stopping with patience 3 on dev 0.5·Official 1C + 0.5·avg macro-F1.
The best epoch was 2–4 in all 15 main runs. Seeds 42, 1337, 2024. One T4 GPU.
XLM-R-base: batch 16 × gradient accumulation 2, encoder lr 2e-5, otherwise identical.

**Decoding.** (i) argmax per head. (ii) rule repair: Type = None ⇒ set the other two to
null. (iii) calibrated legal argmax: per-head temperature fitted on dev by NLL (bounded 0.2–5),
then the argmax of the product of probabilities over the 76 legal tuples.

**BANHADEX (NB3).** `llamafactory_data` train/test JSON. 90/10 train/dev split of train,
stratified on the hateful flag (seed 42): 13,825 / 1,537. Test: 3,841 (47.6% hateful).
Heads: hateful (sigmoid), 7 categories, 7 targets (multi-label sigmoid). Positive weights use
β = 0.25. Rule: Not hateful ⇒ all 14 labels 0. Exact-semantic and EG losses are built on
q = Π(1 − σ(z)). λ goes from 0.01 to 1 over 8 epochs. The checkpoint with the best dev mean
macro-F1 is kept (no early stopping). Decoding: threshold 0.5, repair, or legal argmax.
Gold data break the rule 13 times in train and 4 times in test.

**ERASER (NB2).** Models: the λ_max = 0 and λ_max = 1 (EG) seed-42 checkpoints from the
ablation runs (not the NB1 checkpoints), evaluated on the 1,000-comment slice. Two attributors:
final-layer attention received (mean over heads and valid queries), and |grad×input| of the
predicted-class logit summed over the embedding dimension. For each of the 3 heads:
comprehensiveness replaces the top-k% tokens (k ∈ {5, 10, 20, 50}) with [MASK]; sufficiency
keeps only them plus [CLS]/[SEP]. The score is the drop in the predicted-class probability.
AOPC is the mean over k.

**LLMs (NB4).** TigerLLM-1B-it (FP16) and Qwen2.5-3B-Instruct (4-bit NF4), prompted with
**six** demonstrations, one per Type (the code calls this "5-shot"). There is **no chat
template**: plain-text prompt "Comment: … / JSON:". L0: greedy generation, max_new_tokens = 64,
comment truncated to 600 characters, first `{…}` parsed. Invalid or off-schema outputs fall
back to the all-None tuple. L1: each field chosen by summed log-probability of its allowed
strings, in the order Type → Target → Severity. L2a: as L1, but Type = None returns the
all-None tuple. L2b: Severity → Target → Type, and Type = None is forbidden if either earlier
field is non-null. QLoRA: TigerLLM-1B-it 4-bit, LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o.
15,000 random training comments, half of them type-first and half severity-first.
1 epoch, lr 2e-4, batch 4 × accumulation 8. Evaluated zero-shot.

## 5. Known issues (not fixed, per instructions; decide before submission)

Ordered by impact on the paper:

1. **QLoRA L1/L2 numbers are unreliable.** Training puts the prompt ("…JSON: ") and the
   target ('{"Type": …') in separate tokenizations. Scoring tokenizes '…JSON: {"Type": "'
   together. The token boundary differs, so the scored continuation is off-distribution.
   L0 (generation) is fine. Either re-run NB4 Part 2 scoring with matched boundaries, or
   report only L0 for QLoRA.
2. **NB3 plausibility metric compares WordPiece pieces with whole words.** RESOLVED by re-scoring.
   A piece like "##দের" can never match a word, so the numbers in `banhadex_plausibility_nb3.json` are biased
   downwards (G×I F1 0.267 → 0.401 at word level). `analysis/rescore_nb3_plausibility.py` recomputes the attributions
   from the NB3 seed-42 checkpoints (CPU) and first re-implements NB3's metric unchanged: it reproduces the JSON exactly
   (difference 0.0000 in all 4 cells), which validates the pipeline. Results: `tab:plausibility`,
   `stats/banhadex_plausibility_{rescored,eg_vs_unc,items}.csv`, macros `\vBhxPlaus…`. 427 of the 500 comments have at least
   one gold word; 92.6% of gold words exist as a merged word. Word ranking by max over pieces is the pre-chosen primary
   variant. Sum over pieces gives the same conclusions (well above random; EG−unconstrained CIs include 0). NB3's token
   selection mapped to words is also well above random (no CI computed for its EG−unconstrained difference). The gold "evidence words"
   are only explanation ∩ comment overlap: describe them as a proxy. Never report the `\vBhxPlausProvisional…` macros.
3. **"5-shot" is 6-shot** (six demonstrations, one per Type). Call it 6-shot or few-shot.
4. **No chat template for the instruct LLMs.** This may understate Qwen2.5-3B. Name it as a
   limitation, or re-run with `apply_chat_template`.
5. NB4 notebook text says max_new_tokens = 96 and mentions a "dev early check". The code
   uses 64 and has no dev check. Describe the code.
6. `src/v2_cpu_eval.py` (Drive) writes `\\_` instead of `\_` in LaTeX, and its line 281 does
   not compile on Python < 3.12. Superseded by `analysis/build_manuscript_assets.py`.
7. `KAGGLE_V2_RUN_GUIDE.md` says NB2 reuses NB1 checkpoints. It does not: NB2 trains its own
   λ = 0 / λ = 1 models (that is why they serve as a noise-floor check).
8. The resume kernels trained 7 runs with dynamic pad trimming (`trim_batch`). It is equivalent
   but not bit-identical. List them in the reproducibility appendix (`results/v2/README.md`).
9. Drive copies of the notebooks are older than the Kaggle versions. The authoritative
   sources are `notebooks/kaggle_final/`.

## 6. Threats to validity / limitations to state

* 3 seeds per configuration (df = 2 for t-tests). Run-to-run noise is about as large as the 1C
  effects. Ablations, ERASER and plausibility are single-seed.
* One test set per task. The bootstrap covers item sampling, not distribution shift.
* Exact match is dominated by the all-None class: the trivial all-None predictor gets 0.5638,
  more than any model's raw exact match. Always pair it with the hateful/benign split
  (`tab:exact_decomp`) and macro-F1.
* The C4 mechanism is now tested directly (C4b, `tab:threshold`): a single dev-tuned shift of the
  unconstrained Type=None logit reproduces every loss. The shift is matched on dev hate recall, so no
  test information is used.
* ERASER and plausibility use a mean-pooled encoder with attention and G×I attributions only, one seed.
  Faithfulness conclusions do not transfer to other attributors.
* LLM results: small models, a single prompt, no chat template, 4-bit Qwen, a 1,000-comment slice.
* BANHADEX: rule violations are nearly absent in the gold data and the baseline, so the
  dataset has little room to show a consistency benefit.

## 7. Suggested outline (IEEE conference, ~6 pages + refs)

Skeleton with every table and figure wired in: `main.tex`.

1. **Introduction.** The rule, why consistency matters for moderation, and the question
   "train it or decode it?". Contributions: (i) a controlled comparison of 4 consistency
   losses × 3 decodings, 3 seeds, 2 backbones, 2 datasets; (ii) the finding that losses
   cut violations but cost exact match through a benign→hateful shift, while decoding gives
   0 violations for free; (iii) an LLM decoding ladder; (iv) a faithfulness analysis.
2. **Related work.** Bengali hate speech datasets; multi-task learning; semantic loss and
   neuro-symbolic constraints; constrained decoding; faithfulness evaluation (ERASER).
3. **Task and rule.** Formalise the rule, CVR, and the 76 legal tuples. Data: `tab:data`.
4. **Methods.** Encoder MTL; focal loss (correct form); the 3 losses + cross-task variant;
   λ schedule; the 3 decodings incl. temperature scaling.
5. **Setup.** Hyperparameters, seeds, statistics (t-test + bootstrap + noise floor).
6. **Results.**
   6.1 Main BLP results: `tab:blp_main`, `tab:blp_stats`, `fig_consistency_tradeoff`.
   6.2 Why exact match drops: `tab:exact_decomp`, `fig_lambda_sweep`, `tab:ablations`.
   6.3 Generalisation: `tab:xlmr`, `tab:banhadex`.
   6.4 Faithfulness and plausibility: `tab:eraser`, `fig_eraser_type`, `tab:plausibility`.
   6.5 LLMs: `tab:llm`, `fig_llm_ladder`.
7. **Discussion.** When to prefer decoding; the losses as a recall knob; v1 lessons
   (recipe bugs can produce fake gains). Consider a short "reproducibility note".
8. **Limitations** (§6). **Conclusion.**

Appendix candidates: `tab:diagnostics`, `tab:noise_floor`, `tab:per_class`,
`fig_dev_dynamics`, the full bootstrap table, hyperparameters, the list of resume runs.

## 8. References

`references_v2.bib` keeps the v1 entries that are cited and adds the ones v2 needs.
**Every entry has a `% [key] VERIFY` (or `TODO`) note on the line above it. Check each against DBLP /
ACL Anthology / the publisher before submission.** `banhadex2026` is a placeholder to fill from the PDF.
The end of the file lists the v1 entries that were deliberately dropped. The v1 audit found invalid citations, and these are clearly wrong in v1:

* `dong2025xgrammar` uses a placeholder `arXiv:2501.00000`. `karim2020deephateexplainer` uses a
  placeholder `arXiv:2012.00000`.
* `deyoung2020eraser` has the wrong author list (it lists "Wallace, Eric").
* `xu2018semantic`: the last author is "Van den Broeck, Guy".
* `romero2021hate`, `romero2019bengali`, `hasan2023banglamultihate`, `chen2023tigerbot`,
  `team2023gemini` and `williams2017broad` are not cited in v1's text. Several look fabricated
  ("Romero, E and others"). Do not carry them over.
* `raihan2025tigerllm` and `nishat2025tigerllm` are duplicates with different author orders.
  Keep one and check its authors.
* `romim2022bdshs`, `sazzed2021vulgarity`, `islam2021bangla`, `almaruf2024survey`,
  `hasan2025banglamultihate`, `hasan2025blptask1` and `ashraf2026arrogant`: check venue,
  year and authors.

New entries v2 needs: XLM-R, Qwen2.5, QLoRA, temperature scaling / calibration, ECE,
multi-sample dropout, gradient×input, attention-as-explanation, BANHADEX (the PDF is on
Drive in `docs/references/BanHADEX_ACL2026.pdf`), and the TigerLLM model card.

## 9. Rebuilding everything

```bash
# data: kaggle datasets download adityaroy2004/banglahateml-v2-data --unzip -p DATA
python analysis/validation/validate_nb12.py results/v2 DATA/BanglaMultiHate   # expects test.csv, dev.csv
python analysis/validation/validate_nb34.py results/v2 <dir with test.csv, banhadex_test.json, v2_ids.csv>
python analysis/rescore_nb3_plausibility.py --ckpt_dir <dir with NB3 ml_*_seed42.pt> --data_dir DATA   # CPU (4 cores) ~30 min; needs huggingface.co
python analysis/build_manuscript_assets.py --data_dir DATA
python analysis/make_figures.py
cd paper/v2_draft && pdflatex assets_preview.tex   # every table and figure on a few pages
```
