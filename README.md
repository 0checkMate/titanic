# Titanic: Disciplined Modelling on a Small Dataset

A leak-free, evidence-driven solution to the Kaggle [Titanic](https://www.kaggle.com/competitions/titanic) competition. The aim is not a leaderboard trophy. It is a reproducible workflow in which every feature and every model must earn its place against a rule fixed in advance.

**Result:** a soft-voting blend (logistic regression, random forest, gradient boosting) scoring **83.3% to 83.6%** in repeated stratified cross-validation and **0.77511** on the public leaderboard.

**Result:** a soft-voting blend (logistic regression, random forest, gradient boosting) scoring **83.3% to 83.6%** in repeated stratified cross-validation and **0.77511** on the public leaderboard.

![Survival by class and sex](reports/figures/survival_class_sex.png)

## Three results worth reading first

All models sit within about one point of each other. Only the blend beat the logistic regression baseline under our rule, and it did so again on fresh folds.

| Model | CV accuracy | CV AUC | CV log loss | Train-validation gap |
|---|---|---|---|---|
| Majority class | 61.6% | n/a | n/a | n/a |
| Logistic regression, core features | 79.96% | 0.861 | 0.439 | 1.1 points |
| Logistic regression, core + FamilyBand | 82.92% | about 0.872* | about 0.414* | not measured |
| Random forest, narrow features | 82.89% | 0.869 | 0.419 | 1.6 points |
| Random forest, wide features | 83.10% | 0.875 | 0.411 | 1.9 points |
| Gradient boosting, narrow features | 82.67% | 0.875 | 0.412 | 3.4 points |
| Gradient boosting, wide features | 83.07% | 0.878 | 0.403 | 5.3 points |
| **Soft-voting blend (final)** | **83.32%** | **0.880** | n/a | not measured |

\* Derived from the paired ablation deltas against the baseline, not read directly from a run.

Cross-validation is 5-fold stratified with 5 repeats (seed 42), so every comparison uses identical folds.

### 2. Decisions followed a rule set before the result

A change was accepted only if **AUC and log loss both improved and AUC improved on about 80% or more of the 25 paired folds**. Accuracy alone was never the judge: on 891 rows its standard error is about 1.3 points.

| Comparison | Mean AUC gain | AUC win rate | Outcome |
|---|---|---|---|
| Blend vs logistic regression (seed 42) | +0.0085 | 0.84 | Passed |
| Blend vs logistic regression (fresh seed 7) | +0.0071 | 0.88 | Passed |
| Random forest vs logistic regression | +0.0036 | 0.64 | Failed |
| Gradient boosting vs logistic regression | +0.0064 | 0.64 | Failed |

The blend was re-tested on different fold splits before being accepted, which removes fold luck. It does not remove selection bias from comparing many models on the same 891 passengers.

### 3. Cross-validation overstates the leaderboard, and I report both

| Measure | Accuracy |
|---|---|
| Blend, cross-validation (fresh seed) | 83.6% |
| Public leaderboard (418 passengers) | 77.5% |

The test set's standard error is about 1.8 points, which explains part of the gap. Selection bias in CV and a small distribution shift between train and test plausibly explain the rest. I did not tune against the leaderboard, because that would turn it into a second validation set.

## Feature engineering (`src/features.py`)

All logic lives in one module with three parts, split by what each step may learn from:

| Part | What it does | Leakage status |
|---|---|---|
| `fit_params(train_raw)` | Age medians by Title and Pclass, Fare medians by class, Embarked mode | Learned from train only |
| `count_tickets(train, test)` | Passengers per ticket | Label-free; transductive by design |
| `build_features(raw, params, counts)` | Title, flags, bands, log transforms | Row-wise, identical for both frames |

Preprocessing (scaling, one-hot encoding) sits inside each scikit-learn `Pipeline`, so it is fitted on each training fold only.

The refactor was verified with `assert_frame_equal` against the original exploratory notebook output, and the regenerated `submission.csv` was byte-identical.

### What was kept and dropped, by paired ablation

| Feature | Verdict | Evidence |
|---|---|---|
| FamilyBand, TicketBand, FamilySize, TicketGroupSize | Kept (one per family for the linear model) | AUC +0.008 to +0.012, win rate 0.92 to 0.96 |
| HasCabin, DeckGroup, LogFarePerPerson, AgeMissing | Linear model: dropped. Wide tree sets: kept | Failed the 0.8 win-rate rule alone, small signal for trees |
| IsAlone, LogFare | Dropped | Flat or negative AUC |
| Sex x Pclass, Sex x band interactions | Negative result | Raised accuracy slightly, AUC did not improve; thin cells (13 and 12 passengers) |

Notes on the data: cabin records were partly assembled after the sinking, so part of the `HasCabin` signal is a recording artefact. Fare per person is largely a proxy for passenger class.

## Limitations

* Cross-validation reuses the same 891 passengers for every comparison, so the winning model's score is slightly optimistic.
* The blend is less interpretable than logistic regression. Logistic regression remains the reference model for explanation.
* No hyperparameter search was run. All models were within noise of each other, so tuning would have added selection bias for no measurable gain.
* The 15 zero-fare passengers are unexplained. Treating them as crew or complimentary is a hypothesis only.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place train.csv and test.csv from Kaggle in data/
```

1. `notebooks/01_eda.ipynb`: exploration and feature decisions.
2. `notebooks/02_modelling.ipynb`: preprocessing, cross-validation, ablation, ensemble and the submission file.

## Repository layout

```
src/features.py        feature engineering (the single source of truth)
notebooks/01_eda.ipynb exploratory analysis
notebooks/02_modelling.ipynb  modelling and evaluation
requirements.txt       pinned dependencies
```

Notebook outputs are stripped on commit (`nbstripout`), so figures are not stored in the notebooks.
