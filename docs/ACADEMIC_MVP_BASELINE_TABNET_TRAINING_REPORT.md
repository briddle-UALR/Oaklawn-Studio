# Baseline and TabNet training and held-out evaluation

> **Later work:** this report describes the Hong Kong baseline, and its results stand as written. Its statements that Equibase was not used describe that time. The project owner later confirmed Equibase's academic-research provision, and Equibase was then trained on in a [separate experiment](MULTISOURCE_TRAINING_REPORT.md).

- **Setup:** a separate, **inactive** academic experiment on CC0 data. `models/training_gate.py` was not changed or bypassed, `model_lab.train` was not called, and no model was activated.
- **Result:** both models trained; held-out evaluation complete. **The logistic-regression baseline beat TabNet**, and the baseline was the frozen final model.
- **Experiment (inactive model artifacts and results):** `%LOCALAPPDATA%\OaklawnTabNet\academic_mvp\experiments\hk_cc0_mvp_20261031T004701Z_84ed17\`

> **Hong Kong, not Oaklawn.** The data is the CC0 Hong Kong racing dataset (1997–2005; the source obscures real dates but keeps their order). These numbers show the method works on real races. They are **not** a claim about Oaklawn accuracy. Equibase data was not used.

## 1. Results
**Held-out TEST split:** 958 races, 12,017 runners, scored **once**, after the model choice was frozen.

| Model / race scoring | Top-pick winner accuracy [95% CI] | Race log loss [95% CI] | Race Brier [95% CI] |
|---|---|---|---|
| Uniform (every runner 1/n) | random guess: **0.081** (mean of 1/field size) | 2.5223 [2.5146, 2.5304] | 0.9191 [0.9184, 0.9198] |
| **Logistic regression, softmax (FINAL, frozen)** | **0.227** [0.200, 0.255] | **2.2689** [2.2227, 2.3118] | **0.8735** [0.8623, 0.8835] |
| Logistic regression, normalised share | 0.227 [0.200, 0.255] | 2.2689 [2.2294, 2.3049] | 0.8730 [0.8639, 0.8808] |
| TabNet, softmax (T = 1.1) | 0.186 [0.160, 0.211] | 2.3378 [2.3027, 2.3702] | 0.8889 [0.8815, 0.8954] |
| TabNet, normalised share | 0.186 [0.160, 0.211] | 2.3383 [2.3044, 2.3705] | 0.8890 [0.8820, 0.8952] |

- **Winner accuracy:** the final model picks the winner in **22.7%** of test races, about 2.8× a random guess (8.1%).
- **Log loss:** it improves on uniform probabilities by **0.253 nats per race** (95% CI 0.211–0.300; paired bootstrap over races).
- **TabNet:** it trained correctly but performed **worse** than logistic regression on both validation and test. That is reported as found, not tuned away.
- **Calibration** (test, final model, deciles): the predicted mean win probability follows the observed win rate closely. For example:
  - the lowest decile predicted 1.5% and observed 1.3%
  - the highest decile predicted 23.5% and observed 22.2%
- **Probability sums:** every race sums to 1.000000.

**VALIDATION split** (963 races; the only data used for every choice):

| Model / race scoring | Top-pick [95% CI] | Race log loss [95% CI] | Race Brier [95% CI] |
|---|---|---|---|
| Uniform | random guess 0.081 | 2.5212 | 0.9189 |
| Logistic, share (C = 1.0) | 0.244 [0.216, 0.270] | 2.2366 [2.1985, 2.2728] | 0.8665 |
| **Logistic, softmax (T = 1.0)**: selected | 0.244 [0.216, 0.270] | **2.2335** [2.1901, 2.2747] | 0.8656 |
| TabNet, share | 0.204 [0.178, 0.231] | 2.3228 | 0.8845 |
| TabNet, softmax (T = 1.1) | 0.204 [0.178, 0.231] | 2.3218 | 0.8841 |

The test metrics are slightly worse than validation, as expected for a later, unseen period. The ranking of the models is the same on both splits.

## 2. Method
**Data:** the frozen dataset `hk_cc0_academic_dataset_v1_e35645bf54e8`. All file hashes were re-verified against its manifest, the CC0 licence checked, and the source database SHA-256 unchanged.

| Split | Dates (as stored) | Races | Runners |
|---|---|---|---|
| train | 1997-06-02 → 2003-02-05 | 4,415 | 55,201 |
| validation | 2003-02-09 → 2004-06-17 | 963 | 12,077 |
| test | 2004-06-20 → 2005-08-28 | 958 | 12,017 |

Whole dates only; no race or date spans two splits (preflight and tests).

**Features:** the same 26 pre-race features for both models, defined in the dataset manifest:
- post position, distance
- the horse's earlier-date record: starts, wins, win %, last finish, average of the last 3, days since last, surface starts and win %
- jockey and trainer earlier-date starts and win %, keyed by source ID
- surface flags, identity-known flag
- age, rating, declared weight, carried weight, class, prize, field size, venue

**Not features:** finish, margins, times and final odds. Final odds stay only in the label file and were **not** used, not even as a baseline, because their pre-race availability is not verified.

**Steps, in a fixed order** (`tools/academic_training_experiment_v1.py`):
1. **Train only.** Median imputation and standard scaling (logistic) or median imputation (TabNet), fitted on TRAIN; the same fitted transforms are applied to validation and test (tested).
2. **Logistic regression** (scikit-learn, `C` ∈ {0.01, 0.1, 1.0}, seed 42). `C = 1.0` chosen by validation race log loss; the three were nearly identical (2.2375 / 2.2367 / 2.2366).
3. **TabNet** (pytorch-tabnet 4.1.0, CPU, 4 threads):
   - settings: n_d = n_a = 16, 4 steps, γ = 1.5, learning rate 0.02, batch 1,024 / virtual 128, seed 42
   - at most 60 epochs; early stopping on validation log loss with patience 8
   - it stopped at epoch 18 with the best epoch 10
4. **Race probabilities:** each model's per-runner win probability *p* becomes a race probability in one of two ways:
   - *normalised share:* p / Σp in the race
   - *softmax:* softmax(logit(p) / T) in the race, with one temperature T picked on validation

   A binary probability is not a race probability until it is normalised within the race.
5. **Selection:** lowest validation race log loss chose **logistic / softmax, T = 1.0**. The choice and the SHA-256 of every artifact were written to `selection.json` **before** any test label was read. The code reads test labels only inside `evaluate_test_once`, which refuses if a test result already exists or an artifact changed (tested).
6. **Test:** scored once. Every frozen candidate is reported for transparency; none of those numbers influenced any choice.

**Metrics** come from the project's own `model_lab.evaluate` (no training code from it):
- **Top pick:** the highest-probability runner.
- **Race log loss:** −log of the winner's probability.
- **Race Brier:** Σ over runners of (p − won)².
- **95% intervals:** percentile bootstrap over races (1,000 resamples, seed 42).
- **Uniform row caveat:** its top-pick figure in the JSON is the first-listed runner (a tie-break), so the true random-guess figure (mean of 1/field size) is reported instead.

**Runtime** (CPU): logistic 0.1–1.2 s per fit; TabNet 39 s; the whole run 58 s wall-clock.

## 3. What the models relied on
- **Logistic regression** (largest standardised coefficients): `avg_finish_last_3` −0.434, `past_wins` −0.211, `jockey_win_pct` +0.201, `last_finish` −0.199, `post_position` −0.184.
  - Better recent finishes, a stronger jockey and a lower stall number help.
  - `past_wins` is negative *given* the other features; this is collinearity with win rate, not a causal claim.
- **TabNet** (feature importance): `trainer_starts` 0.187, `avg_finish_last_3` 0.153, `surface_starts` 0.131, `last_finish` 0.128, `jockey_win_pct` 0.097.

## 4. Example test race (final model)
HK:5399, 12 runners. The model ranked the winner first and the runner-up second.

| Rank | Program | Horse (source ID) | Win probability | Actual finish |
|---|---|---|---|---|
| 1 | 2 | HK_CC0:H:1841 | 0.267 | **1** |
| 2 | 5 | HK_CC0:H:4192 | 0.223 | 2 |
| 3 | 11 | HK_CC0:H:955 | 0.119 | 6 |
| 4 | 3 | HK_CC0:H:705 | 0.063 | 3 |
| … | | | | |
| 12 | 9 | HK_CC0:H:179 | 0.017 | 12 |

This race was chosen by a fixed rule (the first race with the most common field size), not as a best case. The full table is in `SUMMARY.md`.

## 5. Saved inactive artifacts
In the experiment folder:

| File | Contents |
|---|---|
| `models/logistic.joblib` | the final model: a scikit-learn pipeline with its imputer and scaler |
| `models/tabnet.zip` + `models/tabnet_imputer.joblib` | TabNet and its imputer |
| `selection.json` | the frozen choice, temperature and artifact SHA-256s; status "INACTIVE experiment; never activated in Studio" |
| `config.json` | settings, feature definitions, splits, dataset hashes |
| `validation_metrics.json`, `test_metrics.json` | all metrics, CIs, calibration, runtimes |
| `test_predictions.csv` | one row per test runner: race, program, horse ID, probability, rank, actual result |
| `SUMMARY.md` | the classroom summary |

Nothing was written to `models/` in the project (tested), and the Studio's active model is unchanged (no `model_meta.json` exists).

## 6. Safety and the entry-point audit
- **The audit:** the existing `tests/test_training_entrypoints.py` requires every function that fits a model to call an authorization check before fitting. The new fit functions call `academic_authorization_problems(dataset)`, which **fails closed** unless all of these hold:
  - the frozen dataset matches its manifest
  - every source file is CC0
  - the source database is unchanged
  - the dataset is outside the project
  - the approval for this experiment is recorded in the script (`ACADEMIC_APPROVAL`, labelled DEC-12)
- **Allowlist change:** the audit's allowlist gained these two sites, with that guard.
- **Equibase refused:** a non-CC0 dataset (for example Equibase) is refused at fit time (test). This is separate from `training_gate.py`, which is unchanged.
- **Order of events:** the real run used the script version from before this guard was added.
- **No second test scoring:** to avoid scoring the test split a second time, the experiment was not rerun after adding the guard. Instead, both models were refit with the current code on train and compared with the saved models on **validation** features only. The maximum difference was **0.0** for both, and TabNet had the same best epoch. So training is deterministic and the guard changed nothing.

## 7. Tests
- **`tests/test_academic_training_experiment_v1.py`: 9 tests, on a synthetic frozen dataset** (never the real one):
  - test labels are read only after `selection.json` exists, and the test frame has no labels before then
  - the test split is scored once
  - artifacts reload and reproduce the saved predictions, with their hashes matching
  - per-race probabilities sum to 1 and are non-negative
  - preprocessing is fitted on train only and deterministic
  - label columns are refused as features
  - no database is opened (`sqlite3.connect` patched to fail during the whole run)
  - no `training_gate`, activation or `model_lab.train` use (AST); the project `models/` folder is unchanged
  - tampered datasets and non-CC0 sources are refused; unsafe output folders are refused
- **The entry-point audit:** passes with the two new sites.

## 8. Reproduce
```powershell
$py = "$env:LOCALAPPDATA\OaklawnTabNet\venv\Scripts\python.exe"
& $py tools\academic_training_experiment_v1.py        # new folder under %LOCALAPPDATA%\OaklawnTabNet\academic_mvp\experiments\
& $py -m unittest tests.test_academic_training_experiment_v1
```
A new run trains the same models (deterministic, seed 42) into a **new** folder. A new run is also a new look at the test split, so treat this run's numbers as the reported result and do not tune on the test results.

## 9. Limitations
- **Not Oaklawn:** Hong Kong 1997–2005 racing; the dates are obscured, so `days_since_last` is approximate. Equibase is not used because its rights are unconfirmed.
- **The pick:** a 22.7% top pick beats chance clearly, but it says nothing about betting value. No market comparison was made, and the model must not be used for wagering.
- **TabNet configuration:** TabNet had one bounded configuration and no search. A different setup might do better; this experiment does not show that.
- **Softmax temperature:** chosen on validation, so validation numbers for the softmax rows are slightly in-sample. The test numbers are not.
- **Weak features:** history starts at the beginning of the data (burn-in). `field_size` is the post-time field.
