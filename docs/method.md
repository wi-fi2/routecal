# Method

Everything here is reproduced by `routecal data && routecal eval`. Numbers are in [results.md](results.md).
Source counts, exclusions per eval (with the distinct score values that make them graded),
near-duplicate counts, the served artifact's checksum and run durations are in
[`results/manifest.json`](../results/manifest.json).

## Data

**Source.** [RouterBench](https://huggingface.co/datasets/withmartian/routerbench), file
`routerbench_0shot.pkl` at commit `784021482c3f320c6619ed4b3bb3b41a21424fcb`, SHA-256
`ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d`. 36,497 prompts, each answered by
11 LLMs, with a score and an estimated cost (USD) per response.

**Pickle handling.** The dataset is published only as pickles, and the Hugging Face datasets server
has no Parquet conversion of it ("no supported data files"). `routecal data` downloads the file from
the official repo at the pinned commit, checks the SHA-256, and loads it with an unpickler that
refuses every global outside a 16-entry allow-list: the pandas and numpy names a DataFrame with
object-dtype columns needs, under both their old and new module paths, plus `builtins.slice` (found by
listing the file's pickle opcodes before ever loading it). pyarrow internals are not on the list, so a
pickle with Arrow-backed columns is refused. It is re-saved as Parquet straight away; nothing
downstream reads the pickle. A long table (prompt x model: score, cost) is built from the Parquet
file in DuckDB.

**Licence and scope.** The dataset card declares no licence (checked 2026-12-16), so the repo
redistributes no RouterBench rows: only aggregate results and per-model accuracy/cost summaries.

**Which prompts.** The study set keeps only evals whose scores are correct/incorrect (0 or 1).
Excluded, with the reason:

| Eval | Prompts | Why |
|---|---:|---|
| grade-school-math (GSM8K) | 7,450 | scores are in steps of 0.25; gpt-4 scores 0.5 on a response that states the right answer (847 / 7 = 121), so the score is not correctness |
| mtbench, mtbench-math, mtbench-reference | 80 | judge scores between 0 and 1 |
| consensus_summary, chinese_idioms | 377 | graded scores |
| test-match | 3 | a harness self-test |

That leaves **28,587 prompts** in six source benchmarks: MMLU (14,042, 57 subjects), HellaSwag
(10,042), ARC-Challenge (1,470), OpenAI-evals sets (1,339: Chinese riddles and poetry, zodiac,
abstract2title, bias detection, accounting audit), Winogrande (1,267) and MBPP (427).

**Tiers.** Accuracy and mean cost of all eleven models on the study set are in
[`results/models.csv`](../results/models.csv). Five are Pareto-efficient (no other model is both
cheaper and more accurate). The rule, fixed before any routing result was seen: frontier = the most
accurate model; mid = the most accurate Pareto model costing at most 1/10 of the frontier;
cheap = the most accurate Pareto model costing at most 3/4 of mid. The rule was fixed before any routing
result was seen, but it was applied to summaries over the whole study set, all six benchmarks
included, so the choice of tiers is not itself held out from the leave-one-benchmark-out test sets.

| Tier | Model | Accuracy | Mean cost per prompt |
|---|---|---:|---:|
| cheap | WizardLM-13B-V1.2 | 0.409 | $0.0000497 |
| mid | Yi-34B-Chat | 0.674 | $0.000132 |
| frontier | gpt-4-1106-preview | 0.816 | $0.00187 |

Mixtral-8x7B (0.552 at $0.0000995) is Pareto-efficient but costs 0.755 of Yi-34B, so the rule passes
over it for the cheap tier.

**Near-duplicate clusters.** Lines that occur in 20 or more prompts (instructions, answer formats,
few-shot blocks) are stripped; the rest is vectorised with word 1-2-gram TF-IDF and prompts with
cosine similarity >= 0.8 are joined into connected components. 517 clusters have more than one
prompt (1,220 prompts in all; the largest is 24 MMLU formal-logic truth-table questions). No cluster
spans two benchmarks.

## The router

For the cheap and mid tiers a classifier predicts P(that tier's model answers correctly | prompt).
At threshold t a prompt goes to the cheapest tier whose probability is at least t, and to gpt-4 when
none is. Sweeping t from 0 to 1 traces a cost-quality curve from always-cheap to always-frontier;
raising t never moves a prompt to a cheaper tier (tested).

Cost is the dataset's recorded cost of the chosen model's response to that prompt, so it includes
the response length the router could not know in advance. Accuracy is the share of prompts the
chosen model got right.

## Features

All fitted state is fit on the training rows of a fold only (tested: rewriting every test row's
text, embedding and labels leaves every training feature bit-for-bit unchanged).

- **Structural / lexical** (20, no fitted state): length in characters and words, lines, mean word
  length, type-token ratio, character entropy, digit / upper-case / punctuation / non-ASCII / CJK
  share, numbers, multiple-choice options, code markers, math markers, wh-words, question marks,
  bullets, a trailing "Answer:" cue.
- **TF-IDF -> TruncatedSVD** (64): word 1-2-grams, min_df 3, 50k features.
- **Sentence embeddings -> PCA** (32): `BAAI/bge-small-en-v1.5` at revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, first 256 tokens, cached to disk with a key over the
  texts and the model.
- **Neighbour difficulty** (4): over the 20 most similar training prompts by embedding cosine, the
  share each tier (cheap, mid, frontier) got right, and their mean similarity. On training rows it
  is computed out-of-fold with a 5-fold GroupKFold by near-duplicate cluster, so no row sees its own
  label or a near-duplicate's (tested). Test rows use all training rows.

These sit in a scikit-learn `ColumnTransformer` (structural passthrough, TF-IDF -> SVD, embeddings
-> PCA) followed by the supervised neighbour transformer.

## Models

Logistic regression (standardised features), scikit-learn `HistGradientBoostingClassifier`,
LightGBM and XGBoost. Hyperparameters come from a small grid (`models.GRIDS`) searched by
out-of-fold log loss in the inner folds: two entries for logistic regression and LightGBM, one each
for HistGradientBoosting and XGBoost (so for those two the search is a no-op). The grids are
small because the machine the experiments ran on was shared with other heavy jobs; this is a limit
of the study, not a choice made from results.

## Validation

Three outer splits:

- **random**: 5-fold KFold over prompts.
- **grouped**: 5-fold GroupKFold over near-duplicate clusters. In-distribution: every benchmark is
  on both sides.
- **leave-one-benchmark-out (LOBO)**: six folds; each holds out one benchmark entirely. Training rows
  whose cluster appears in the held-out benchmark would be dropped (there are none).

Inside each outer training set a 3-fold GroupKFold (by cluster) does three jobs: picks
hyperparameters, produces the out-of-fold predictions the calibrators are fit on, and produces the
out-of-fold predictions the deployable threshold is chosen on. These inner folds mix the training benchmarks, so
everything chosen on them is chosen in-distribution, even inside a leave-one-benchmark-out fold. An
inner leave-one-benchmark-out for the threshold would match the outer test; it was not run. The feature pipeline is refit in every
inner and outer fold.

**Leakage experiment.** The same LightGBM (first grid entry, no tuning) and features under random,
grouped and LOBO splits, plus two ways of computing the neighbour feature wrongly under random
splits: (a) once on the whole dataset before splitting, with each row among its own neighbours, so
test rows' labels reach their features; (b) in-sample on the training rows only, so training rows
see their own label but test rows do not. The gaps are reported as they came out.

## Calibration

Platt scaling (a logistic regression on the logit of the score) and isotonic regression, each fit on
the inner out-of-fold predictions of the outer training set and applied to the outer test
predictions. Reported per tier on the pooled test predictions: ECE (15 equal-width bins), Brier
score, log loss and AUC.

## Operating points and intervals

Against always-frontier (gpt-4 on every prompt):

- **saving at <= 1 point drop**: the largest cost saving among curve points whose accuracy is at
  most 1 percentage point (absolute) below always-frontier. The threshold is read off the test
  curve, so this is the best a threshold could do on that data, not what a deployed router would get.
- **threshold chosen on training folds**: each LOBO fold picks its threshold on its own training
  benchmarks' inner out-of-fold predictions (the largest saving within 1 point there) and applies it
  to the held-out benchmark unchanged. This is what a deployed router would get, and it shows whether
  the threshold transfers.
- **accuracy retained at 25% / 50% of frontier cost**: the best curve accuracy within that budget,
  divided by always-frontier accuracy.

95% intervals are percentile bootstraps over prompts (1,000 resamples). On each resample every
method and always-frontier are recomputed on the same prompts, and the best-of-curve statistics
re-pick their threshold.

**Baselines.** Always-cheap, always-mid, always-frontier; **random at matched cost** (the expected
accuracy of routing at random between two tiers at any mixing rate, which is the line between the
single-model points); a **length heuristic** (prompts shorter than a cut-off go to the mid tier, the
rest to gpt-4; the cut-off is swept, or chosen on the training folds like the router's threshold);
and logistic regression on the same features. RouteLLM's matrix-factorisation router was not
reproduced: it is trained on pairwise preference data rather than per-response correctness, and a
faithful port was not cheap.

## Drift

`routecal drift batch.parquet` computes the 20 structural features and the router's two
probabilities for a batch of prompts and compares each to the reference stored in the artifact:
population stability index (alert above 0.25) and a two-sample KS test. For PSI, a whole-number column
with at most 10 distinct reference values (a flag or small count) gets one bin per value plus an
"other" bin; any other column is cut at the reference's deciles into right-closed bins, so a point
mass such as "no non-ASCII characters" keeps its own bin. (An earlier version used plain decile bins.
On a flag whose minority share is under 10%, every decile edge but the first is the same value, so all
rows fell into one bin and PSI was 0: `has_answer_cue` on the MBPP batch had KS 0.942 and PSI 0.0.
The regression test reverses such a flag.)
The reference is 5% of near-duplicate clusters held out from training, scored by the served model
itself; out-of-fold predictions are not used because the final model, fit on more rows, is more
confident than the fold models and would look like drift on data from the training distribution.
