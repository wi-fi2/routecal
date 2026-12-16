# routecal

**Live site:** [wi-fi2.github.io/routecal](https://wi-fi2.github.io/routecal/)

**A cost-aware LLM router built with classical ML, evaluated on benchmarks it never saw.**

Gradient-boosted classifiers predict whether a cheap model (WizardLM-13B) or a mid-priced model
(Yi-34B) will answer a prompt correctly. The router sends each prompt to the cheapest model whose
calibrated probability of success clears a threshold, and to gpt-4 otherwise. The data is
[RouterBench](https://huggingface.co/datasets/withmartian/routerbench): 36,497 prompts, each already
answered by 11 LLMs with correctness and cost recorded, so the whole study makes zero LLM calls. No
RouterBench rows are redistributed here (its card declares no licence); see
[provenance](results/manifest.json).

The project is mostly about measuring this honestly: leakage-safe features, grouped and
leave-one-benchmark-out validation, out-of-fold calibration, bootstrap intervals, and a leakage
experiment that shows how far a careless setup would overstate the result.

## Headline

On benchmarks the router never saw (train on five source benchmarks, test on the sixth, pooled over
all six), with the routing threshold chosen in advance on the training benchmarks, as a deployed
router would have to:

| Router | Cost saved vs always-gpt-4 | Accuracy drop (pts) | Random routing at the same cost: drop (pts) | Router minus random (pts) |
|---|---|---|---|---|
| LightGBM + isotonic (the default, fixed before any result) | 17.5% [17.0, 18.0] | 2.37 [2.12, 2.59] | 2.68 [2.55, 2.82] | 0.32 [0.11, 0.53] |
| XGBoost + isotonic | 20.6% [20.1, 21.2] | 2.00 [1.75, 2.24] | 3.16 [3.00, 3.31] | 1.16 [0.93, 1.38] |
| HistGradientBoosting + isotonic | 22.1% [21.5, 22.7] | 2.21 [1.97, 2.47] | 3.38 [3.23, 3.53] | 1.17 [0.94, 1.39] |
| Logistic regression + Platt, same features | 26.9% [26.2, 27.6] | 4.63 [4.33, 4.94] | 4.12 [3.92, 4.31] | -0.51 [-0.75, -0.27] |
| Length heuristic (short prompts to Yi-34B) | 10.8% [10.1, 11.5] | 1.46 [1.28, 1.64] | 1.66 [1.53, 1.80] | 0.20 [0.01, 0.37] |

- **The 1-point target is missed on unseen benchmarks.** The threshold was chosen to cost at most
  1 pt of accuracy on the training benchmarks. On the held-out ones the default router saves 17.5%
  and loses 2.37 pts, and all nine gradient-boosted variants (three models x raw / Platt / isotonic)
  lose 2.00 to 3.02 pts.
- **At the cost it lands on, it beats random routing, by a little.** Random routing that spends
  exactly what the router spent loses 2.68 pts, so the default router is 0.32 pts [0.11, 0.53]
  better. Across the nine gradient-boosted variants the margin is 0.32 to 1.17 pts, every interval
  above zero. Logistic regression on the same features does worse than random (-0.45 to -0.55 pts).
- **Per benchmark it varies widely.** For the default router, cost saved is 0.2% / 7.9% / 29.1%
  (min / median / max over the six held-out benchmarks), the accuracy drop 0.00 / 0.40 / 4.14 pts,
  and the margin over random 0.06 / 0.22 / 0.84 pts. The unweighted mean of the six is 10.4% saved,
  1.07 pts lost and 0.36 pts better than random. The pooled numbers are dominated by MMLU (14,042
  prompts) and HellaSwag (10,042).

Always-gpt-4 gets 81.61% right at $0.00187 per prompt on the 28,587 RouterBench prompts with binary
correctness. Intervals are 95% paired percentile bootstraps over prompts (1,000 resamples): the
router, the single models and the random mixture are recomputed on the same resample. The fitted
models and thresholds stay fixed, so the intervals leave out benchmark-level uncertainty (six
benchmarks are six draws) and the uncertainty from refitting. Only the default was chosen in advance;
the other rows were picked for this table after seeing the results. All twelve variants:
[docs/results.md](docs/results.md#headline-the-deployable-router-on-held-out-benchmarks-against-random-routing-at-the-same-cost),
raw numbers: [results/headline.json](results/headline.json).

## More results

**Best threshold read off the test curve** (an upper bound: the threshold is picked on the test data)
and accuracy at a fixed budget, on the same held-out benchmarks:

| Router | Cost saved within 1 pt of gpt-4's accuracy | Accuracy kept at 50% of gpt-4's cost |
|---|---|---|
| LightGBM + isotonic (default) | 6.8% [4.0, 10.7] | 92.3% [91.1, 92.8] |
| XGBoost + Platt (best of 12 variants on this column, picked after seeing results) | 16.8% [14.7, 19.1] | 92.7% [92.1, 93.2] |
| Logistic regression + Platt, same features | 6.1% [5.1, 6.5] | 91.3% [90.7, 91.7] |
| Length heuristic | 10.0% [9.3, 10.8] | 85.0% [84.4, 85.5] |
| Random routing at matched cost | 6.5% [6.2, 6.8] | 90.6% [90.2, 91.0] |

**In-distribution** (5-fold grouped by near-duplicate cluster, every benchmark on both sides), the
same LightGBM + isotonic router saves 27.7% [24.6, 30.3] within 1 pt, and the threshold chosen on
the training folds holds: 25.0% saved for a 0.66 pt [0.43, 0.87] drop.

What the data says:

1. **Routing across benchmarks is hard, and the gain over random is modest.** On a held-out
   benchmark the classifiers' AUC falls to 0.52 to 0.53 for the cheap tier (close to chance) and
   0.62 to 0.63 for the mid tier. On the test curves the gradient-boosted routers beat random
   routing at every point from about 34% to 36% of gpt-4's cost upward, by at most 1.8 to 2.3 pts
   ([plot](docs/frontier_lobo.png), [results/lobo_curves.csv](results/lobo_curves.csv)). Below that
   they do worse than random, because they send prompts to the cheap model on near-chance
   predictions.
2. **A threshold tuned in-distribution does not transfer.** Chosen on the training benchmarks to cost
   at most 1 pt, it lost 2.00 to 3.02 pts on the held-out ones for every gradient-boosted variant.
   Calibration does not fix this; it is a shift problem. On held-out MMLU the default router lost
   4.14 pts in all, 3.14 pts beyond the 1-pt target; on HellaSwag it held (0.73 pts).
3. **Calibration works where the data matches.** Isotonic scaling cut LightGBM's ECE from 0.0183 to
   0.0085 (mid tier) in-distribution, and from 0.0714 to 0.0487 on held-out benchmarks, with Brier
   improving in both cases. Platt and isotonic are close; isotonic's step function makes the
   best-of-curve savings noisier.

### The leakage experiment

The same LightGBM, features and data under different splits (best-threshold cost saved within 1 pt):

| Setup | AUC mid tier | Cost saved |
|---|---:|---|
| random KFold + neighbour-difficulty feature computed on all rows before splitting (the bug) | 0.7625 | 30.7% [28.6, 32.4] |
| random KFold, feature computed correctly (out-of-fold) | 0.7297 | 26.5% [23.1, 28.5] |
| GroupKFold by near-duplicate cluster | 0.7330 | 26.6% [23.7, 29.4] |
| leave-one-benchmark-out | 0.6204 | 10.7% [9.3, 12.7] |

The feature is "how often each model was right on the 20 most similar prompts". Computed on the
whole dataset before splitting, each test prompt counts its own label among its neighbours, and the
number goes from 26.5% to 30.7%. Grouping by near-duplicate cluster changed nothing measurable:
only 1,220 of 28,587 prompts have a near-duplicate. The large gap is distribution shift. A random
split of the same data reports 2.5 times the saving that a held-out benchmark delivers. A subtler
version of the bug, where only the training rows see their own label, made results *worse*
(22.0%), because the model learns to trust a feature that is weaker at test time.

### Other findings

- **Features** (leave-one-benchmark-out, LightGBM, untuned and uncalibrated, best threshold):
  structural features alone save 5.8%, adding TF-IDF gives 8.7% and adding embeddings 13.0%
  [10.9, 14.4]. The out-of-fold neighbour feature then *lowers* it to 10.7% [9.3, 12.7]: it hurt
  across benchmarks, even though SHAP ranks it first in-distribution. (The two intervals overlap;
  they come from separate runs, not a paired comparison.)
- **Drift**: the PSI/KS check flags every benchmark against the others (max PSI 4.3 to 18.2, 11 to 16
  of 20 features alerting) and nothing on a random split (max PSI 0.013). Each benchmark is a
  different distribution, which explains finding 1.

### The served model

`routecal train` fits LightGBM + isotonic on 27,155 prompts. A random 5% of near-duplicate clusters
(1,432 prompts) is held out as the drift reference. The threshold chosen on inner folds is 0.845
([results/served_model.json](results/served_model.json)). Through `routecal drift`, a random batch of
1,000 study prompts raised no alert (max PSI 0.03, exit code 0), while the 427 MBPP prompts raised
15 (max PSI 12.2, exit code 1; [results/](results)).

The served model keeps the neighbour feature, although the ablation above says it hurt on held-out
benchmarks: the headline numbers were measured with it, and the deployable-threshold result without
it was never measured, so swapping it out would serve a configuration nobody evaluated. It costs
size: its stored training embeddings and labels pickle to about 42 MB of the artifact's 57,968,538
bytes ([results/manifest.json](results/manifest.json)). `routecal train --no-neighbours` builds the
router without it. The first `/route` call starts the embedding worker and loads bge-small, so it is
much slower than the calls after it (latency was not measured for this README).

## How it works

```mermaid
flowchart LR
    RB[(RouterBench pickle<br/>pinned commit + SHA-256)] --> U[allow-listed unpickle<br/>to Parquet, DuckDB tidy]
    U --> S[study table<br/>28,587 binary-scored prompts<br/>near-duplicate clusters]
    S --> F[features, fit per fold<br/>structural + TF-IDF/SVD<br/>+ bge-small/PCA + OOF neighbours]
    F --> M[classifiers per tier<br/>LR / HGB / LightGBM / XGBoost<br/>inner-fold tuning]
    M --> C[Platt / isotonic<br/>fit on inner OOF]
    C --> P{threshold t:<br/>cheapest tier with p >= t}
    P --> E[eval: random / grouped / LOBO<br/>bootstrap frontier, SHAP, drift]
    P --> A[joblib artifact<br/>version + schema hash]
    A --> API[FastAPI /route]
    A --> D[drift check<br/>PSI / KS]
```

| Module | What it does |
|---|---|
| [`data`](src/routecal/data.py) | download at a pinned revision, checksum, allow-listed unpickle, Parquet, DuckDB long table, tier rule, near-duplicate clusters |
| [`features`](src/routecal/features.py), [`embedder`](src/routecal/embedder.py) | `ColumnTransformer` (structural, TF-IDF -> SVD, embeddings -> PCA) + out-of-fold neighbour difficulty; bge-small in a worker process |
| [`models`](src/routecal/models.py) | classifier factory and tuning grids |
| [`calibrate`](src/routecal/calibrate.py) | Platt, isotonic, ECE, Brier |
| [`validate`](src/routecal/validate.py) | random / grouped / LOBO splits, nested CV |
| [`policy`](src/routecal/policy.py) | routing rule, cost-quality curve, operating points, paired bootstrap |
| [`explain`](src/routecal/explain.py) | SHAP |
| [`ops`](src/routecal/ops.py), [`api`](src/routecal/api.py) | versioned artifact, drift check, `/route` |
| [`evaluate`](src/routecal/evaluate.py), [`report`](src/routecal/report.py) | the experiments and the results page |

Method details, including what was excluded and why: [docs/method.md](docs/method.md).

## Quick start (keyless, about a minute after the install)

No dataset download, no torch, no API key. Everything below runs from files in the repo.

```bash
pip install -e .                      # Python 3.10+; core dependencies only
routecal eval --stage report          # rebuild docs/results.md from the committed results/*.json
routecal train --study examples/synthetic_study.csv --structural-only --reference-frac 0.2 --out artifacts/demo.joblib
routecal route --model artifacts/demo.joblib "Write a Python function that reverses a list."
routecal drift examples/batch_like_training.csv --model artifacts/demo.joblib   # exit code 0: no alert
routecal drift examples/batch_code.csv --model artifacts/demo.joblib            # exit code 1: drift
routecal serve --model artifacts/demo.joblib  # then, from another shell:
curl -s localhost:8000/route -H 'content-type: application/json' -d '{"prompt": "What is 17 * 23?"}'
```

**The demo model is a toy.** `examples/synthetic_study.csv` holds 2,000 made-up prompts (quiz,
arithmetic, code, story, essay) whose "correct" labels and costs come from a hand-written rule in
[`examples/make_synthetic.py`](examples/make_synthetic.py). No RouterBench rows are in the repo.
The demo router learns that rule from the 20 structural features, so its decisions say nothing about
real LLMs. It exists so `train`, `route`, `serve` and `drift` can be tried without the 31-minute
embedding step. On the shared M1 the four commands after the install took 9 s, 21 s, 8 s and 13 s.

The Docker image serves a mounted artifact (CI builds it, trains this demo artifact inside it,
serves it and checks a `/route` response):

```bash
docker build -t routecal .
docker run -p 8000:8000 -v "$PWD/artifacts:/models:ro" -e ROUTECAL_MODEL=/models/demo.joblib routecal
```

## Research reproduction

This is the full study: it downloads RouterBench, embeds every prompt and refits every model.

```bash
pip install -e ".[research,dev]"      # adds sentence-transformers (torch), xgboost, shap, matplotlib
routecal data                         # download at the pinned commit, Parquet, study table, embeddings (cached)
routecal eval                         # every experiment -> results/*.json, docs/results.md
routecal train                        # artifacts/router.joblib (LightGBM + isotonic), the served model
routecal route "Which planet is the largest?\nA) Mars\nB) Jupiter\nAnswer:"
routecal serve                        # POST /route {"prompt": "..."}; GET /health
routecal drift new_prompts.parquet    # exit code 1 if any feature's PSI > 0.25
```

The first full `routecal eval` took 2,504 s (41.7 minutes) on an Apple M1 with 16 GB, using at most
four cores, while other heavy jobs shared the machine; the leakage stage was later re-run on its own
(1,608 s). Embedding the prompts took 1,862 s (31.0 minutes). These come from the run logs and are
recorded with the source counts, exclusions and artifact checksum in
[results/manifest.json](results/manifest.json) (`routecal eval --stage manifest`).

**Data licence.** RouterBench's Hugging Face card declares no licence (checked 2026-12-16). This repo
redistributes none of its rows: `routecal data` downloads them from the official repo, and only
aggregate results and per-model summaries are committed.

## Limits

- **One dataset, old models.** RouterBench's responses come from 2023 models (gpt-4-1106,
  claude-v2, Yi-34B). The tiers, prices and their gaps are of that time.
- **The cost is known only afterwards.** Cost is the recorded cost of the chosen model's actual
  response, so it includes output length the router cannot see.
- **A fifth of RouterBench is out.** GSM8K, MT-Bench and two other evals have graded scores (gpt-4
  scores 0.5 on a correct GSM8K answer), so they are not correctness labels: 7,910 of 36,497
  prompts ([per eval](results/manifest.json)). Math word problems are therefore missing from the study set.
- **Six benchmarks are six data points for shift.** The leave-one-benchmark-out result is pooled
  over six very different held-out sets, and it is dominated by MMLU (14,042) and HellaSwag
  (10,042). Per-benchmark results vary widely ([table](docs/results.md#per-held-out-benchmark-lightgbm--isotonic)).
- **Best-threshold numbers are optimistic.** They pick the threshold on the test data. The
  training-benchmark threshold column is the deployable one. Percentile intervals for a
  best-of-curve statistic are irregular: for XGBoost + isotonic the estimate (8.7%) sits near the
  lower end of its interval [8.3, 16.1].
- **Almost no tuning.** The grids have two entries for logistic regression and LightGBM and one
  each for HistGradientBoosting and XGBoost, so for those two the inner-fold "tuning" was a no-op.
  The grids are small because the machine was shared with other heavy jobs. Where there was a
  choice, every fold picked the same entry ([results/lobo_params.json](results/lobo_params.json)).
  Better tuning might move the gradient-boosting numbers. It is unlikely to fix shift.
- **Inner folds are in-distribution by design.** The threshold, the calibrators and the
  hyperparameters are chosen on inner GroupKFold folds that mix the five training benchmarks, so
  they are tuned for data like the training set; that is a likely reason the threshold overshoots
  on a new benchmark. Choosing the threshold by an inner leave-one-benchmark-out over the five training
  benchmarks is the obvious next experiment. It was not run.
- **The tiers were chosen on the whole study set.** The tier rule was fixed before any routing
  result, but it was applied to accuracy and cost summaries over all 28,587 prompts, held-out
  benchmarks included ([results/models.csv](results/models.csv)). The choice of models is not
  itself held out.
- **Variants other than the default were picked after seeing the results.** The default
  (LightGBM + isotonic) was fixed in advance. The other rows of the headline table, and XGBoost +
  Platt as the best of 12 on the best-threshold column, carry that selection bias.
- **Prompts are cut to 256 tokens for the embeddings.** Long MMLU law questions lose their ends.
- **The Docker image was not built locally**, since this machine has no Docker. CI builds it.
- **The artifact is 58 MB** (57,968,538 bytes), about 42 MB of it the training embeddings and
  labels the neighbour feature searches (see [the served model](#the-served-model)).
- **The embedder runs in a separate process.** On macOS, torch in the same process as LightGBM
  hangs or crashes on OpenMP initialisation whatever the import order, so `embedder.py` runs in a
  spawned worker (tested: the router process never imports torch).
- RouteLLM's matrix-factorisation router was not reproduced. It is trained on pairwise preferences,
  not per-response correctness, and a faithful port was not cheap.

## Related work

- **RouterBench** (Hu et al., 2024, [arXiv:2403.12031](https://arxiv.org/abs/2403.12031)): the
  dataset and benchmark. routecal uses its 0-shot file and adds leave-one-benchmark-out
  evaluation.
- **RouteLLM** (Ong et al., 2024, [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)): learned
  strong/weak routers (matrix factorisation, BERT, causal LLM) trained on preference data.
- **FrugalGPT** (Chen et al., 2023, [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)): LLM
  cascades with a learned scorer that decides when to stop. routecal routes before any call, so it
  never pays for a cheap answer it then throws away. It also cannot look at that answer.

## Development

```bash
pip install -e ".[dev]"
pytest -q && ruff check .
```

The tests run without the dataset or torch. They cover leakage guards (a row never sees its own or
a near-duplicate's label; rewriting test rows changes no training feature; the before-splitting bug
does leak), fold isolation, calibration math, the policy (monotone in the threshold, Pareto front,
the drop constraint), the artifact's schema check, drift, and the API. They also run the keyless
quick start end to end and check that `docs/results.md` is exactly what `routecal eval --stage report`
builds from the committed `results/`.

MIT licence.
