# Do Counterfactual Explanations Reveal Clever Hans?

Code and output for the research paper *Do Counterfactual Explanations Reveal Clever Hans? Detecting a Planted Shortcut in Credit Scoring* (Joran van Hemmen, Psychology of AI, Tilburg University, 2026).

The study plants a synthetic shortcut feature in the German Credit dataset and tests whether DiCE counterfactual explanations reveal that a model relies on it, and whether this depends on how strong the shortcut is.

## What the experiment does

1. **Data.** Loads the UCI Statlog German Credit data (1,000 applicants, 20 features) and translates the coded categories into readable labels. The label is credit risk: 1 = good, 0 = bad.
2. **Planting the shortcut.** Adds a binary feature `application_channel` (online or branch) that matches the label with probability *p*: good risks apply online with probability *p*, bad risks with probability 1 − *p*. The levels are *p* ∈ {0.5, 0.7, 0.85, 0.95}; *p* = 0.5 is the clean control.
3. **Two test sets.** The normal test set uses the same *p* as training. The broken test set has the same applicants, but the channel is a fair coin flip. The drop in balanced accuracy between the two is the *Clever Hans gap*.
4. **Models.** Logistic regression and random forest with balanced class weights, tuned with 5-fold stratified cross-validation. One model per seed, level and model type.
5. **Counterfactuals.** DiCE (genetic method, 500 iterations) generates five counterfactuals with target class "good" for every rejected bad-risk test applicant. All features may change.
6. **Measures.** For every counterfactual the notebook records which features changed and whether the shortcut was *needed*: put the original channel back, predict again, and check whether the decision falls back to "bad". It then computes the detection rate, the person-level rate and the counterfactual rank of the shortcut (the "blind auditor").
7. **Tests.** H1: one-sided Fisher's exact test per level against the clean model, with Holm correction. H2: Spearman correlation. H3: a descriptive rule. The hypotheses are written at the top of the notebook.

Everything is repeated over five seeds (42–46). Each seed gives a new split, a new planting and new DiCE runs.

> **Notation:** the code uses `p` for the shortcut strength. The paper calls it *s*.

## Main results (random forest, means over five seeds)

| *p* | Balanced accuracy, normal test | Balanced accuracy, broken test | Detection rate (changed and needed) |
|---|---|---|---|
| 0.5 (clean) | .71 | .70 | 4.9% |
| 0.7 | .75 | .64 | 67.6% |
| 0.85 | .84 | .53 | 98.1% |
| 0.95 | .95 | .48 | 100% |

H1 and H2 were supported for both models. H3 (the shortcut stands out without knowing which feature to check) was not supported. The counterfactuals changed about 9 of the 21 features on average, and credit amount was changed in almost all of them. See `summary.csv` and `tests.csv` for all numbers, including logistic regression.

## Repository contents

| File | What it is |
|---|---|
| `Code_Counterfactual_CleverHans.ipynb` | The full pipeline: data, planting, models, DiCE, measures, tests and figures |
| `run_executed.ipynb` | Executed copy of the run that the paper reports, with all outputs |
| `requirements_used.txt` | Exact package versions of that run |
| `run_log.json` | Settings, package versions, SHA-256 hash of the data file, best hyperparameters per model, DiCE failures and timings |
| `german/german.data` | The UCI data file (downloaded by the notebook if missing) |
| `cfs.pkl` | All DiCE counterfactuals and the queried applicants (pickle; load with pandas 2.x) |
| `performance_per_seed.csv` | Accuracy, balanced accuracy, F1 and Clever Hans gap per seed, model and level |
| `scores_per_cf.csv` | One row per valid counterfactual: features changed, shortcut changed, shortcut needed |
| `scores_per_person.csv` | One row per explained person: detected, detected and needed, person-level rate |
| `ranks_per_seed.csv` | Counterfactual rank and permutation rank of the shortcut per seed, model and level |
| `summary.csv` | Pooled results per model and level |
| `tests.csv` | Results of the statistical tests (H1, H2) |
| `fig_example_seed42_person9.pdf` | Figure 1 in the paper: example counterfactuals for one applicant |
| `fig_features_changed.pdf` | Figure 2 in the paper: share of counterfactuals that change each feature |
| `fig_clever_hans_gap.pdf`, `fig_detection.pdf` | Extra figures (not in the paper) |

## How to run

Requirements: Python 3.11 and Jupyter.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements_used.txt jupyter
jupyter notebook Code_Counterfactual_CleverHans.ipynb
```

Run all cells from top to bottom. The notebook downloads `german.data` from the UCI repository if it is not in `german/`, checks that it has 1,000 lines, and logs its hash.

- **Full run:** about an hour on an Apple Silicon Mac (most of it is DiCE).
- **Quick test:** set `QUICK = True` in the first code cell. This uses 2 seeds, 15 bad-risk applicants per seed, three counterfactuals per person and DiCE's random method, so it runs much faster. Use it to check that everything works; the numbers will not match the paper.

### Redrawing the paper figures without re-running

The last two code cells of the notebook only read `cfs.pkl` and redraw Figures 1 and 2 in the paper's style (serif font, 7-inch width). They have their own imports, so you can run them on their own.

The trained models were not saved. So the P(good) values in Figure 1 are written into that cell by hand, taken from the original run. A full re-run computes them again.

## Reproducibility

- Seeds are fixed for the split, the planting and every DiCE call. DiCE has no seed argument, so `random` and `numpy` are seeded per person. The same seed is used at every level of *p*.
- Within a seed, each applicant gets one random number that is reused at every *p*. The levels are therefore nested: an applicant whose channel matches the label at 0.7 also matches at 0.85 and 0.95.
- With the versions in `requirements_used.txt`, a re-run should give the same results. Other versions of scikit-learn or DiCE may give slightly different numbers.

## Data

Hofmann, H. (1994). *Statlog (German Credit Data)* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

The `application_channel` feature is synthetic. It is not part of the original dataset.

## Use of AI tools

Claude (Anthropic) helped write and debug parts of this code, among others the necessity check, the duplicate check and the two cells that redraw the paper figures. See the AI statement in the paper for the full disclosure.
