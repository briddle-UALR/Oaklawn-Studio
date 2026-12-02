# V2.9 final evaluation

**Not an independent test.** November–December 2023 was scored once by V1 on 2026-10-31. This is the second look at the same races. Nothing below was used to choose or change any model. The results are for academic research only. No model is active, and nothing here is for wagering.

Code: `tools/v2_final_evaluation.py` (stages `select`, `freeze`, `evaluate`). Frozen models: `%LOCALAPPDATA%\OaklawnTabNet\v2_development\models\v2_final_20261201T231140Z\`.

## 1. Selection (frozen before the test was opened)
**The rule was written to disk before the three missing development fits** (`v29_selection_rule.json`): in each family, choose the smallest configuration (60 < 100 < 207) whose September–October log loss is within 0.002 of the family's best.

| Family (CatBoost race softmax) | 60 | 100 | 207 | Chosen |
|---|---|---|---|---|
| Primary (with morning line) | 1.6921 | 1.6874 | **1.6853** | **207** (100 is 0.0022 behind) |
| Secondary (no morning line or past odds) | 1.7040 | **1.7023** | 1.7004 | **100** (within 0.0018) |

**Frozen models**, all trained on January–August 2023, V1's training period:

| Name | Model | Features | Iterations | Scoring |
|---|---|---|---|---|
| `primary` | CatBoost QuerySoftMax (race softmax), GPU | 207 card-time | Early stopping on the inner split | Raw race softmax |
| `secondary_no_market` | The same | 100 card-time, no market | The same | Raw race softmax |
| `academic_logistic_full` | Logistic regression (C = 1.0, clip + indicators), race share | 207 | n/a | Race share |
| `morning_line_baseline` | p ∝ ML^1.29 within the race | 1 | n/a | |

TabNet is kept for academic comparison through its development results ([V2_MODEL_COMPARISON_REPORT.md](V2_MODEL_COMPARISON_REPORT.md)). It was not frozen or test-scored, being clearly worse on development data.

`FROZEN.json` records the SHA-256 of every artifact, the four V2 code files and the dataset manifest. The evaluation refuses to run if any of them changed, and a lock file refuses a second evaluation of the same freeze. The lock was written **before** any test row was read.

## 2. Final leakage audit
| Check | Result |
|---|---|
| Every selected feature available at card time | Yes. Feature classes: V1 card/history, V2 card/history, card field (`cf_`), earlier-date charts |
| Chart-derived `pt_` features | None in any frozen model |
| Starter-derived features | None. Late scratches cannot change card-time inputs: the card field is fixed when the card is written. On real data, card entries reproduce every starter's own values (0 mismatches) and the card-field size equals V1's card count on 100% of rows. A synthetic test removes a starter and finds every other runner's `cf_` features unchanged |
| Odds-free model | No direct or derived market column: no morning line, no `cf_ml_*`, no past-race final odds or favourite flag (checked by code before freezing) |
| Test data in selection or preprocessing | No. Selection and every preprocessing statistic came from January–August development rows. The development loader drops November–December rows and labels. Test rows are read only by `load_test_rows`, after the freeze |
| Card-time vs retrospective | Features are card-time. **Scoring is retrospective at post time:** probabilities are normalized over the runners that actually started (V1's protocol). A runner's raw card-time score never depends on who started, but its final probability is renormalized over the starters |

## 3. Results: November–December 2023 (4,757 races, 37,795 runners; identical races and runners for all models)
Brackets are 95% bootstrap intervals over races.

| Model | Race log loss | Winner | Top-2 | Top-3 | Race Brier | ECE |
|---|---|---|---|---|---|---|
| V1 logistic (saved predictions) | 1.7851 [1.7671, 1.8027] | 31.7% [30.4, 33.0] | 52.8% | 68.6% | 0.7922 | 0.009 |
| Calibrated morning line | 1.8024 [1.7825, 1.8226] | 31.6% [30.3, 32.9] | 52.1% | 67.0% | 0.7979 | 0.005 |
| **V2 primary (CatBoost race softmax, 207)** | **1.7418** [1.7215, 1.7627] | **32.8%** [31.6, 34.2] | **54.5%** | 69.6% | **0.7818** | 0.004 |
| V2 secondary, no market (100) | 1.7579 [1.7384, 1.7781] | 32.0% [30.6, 33.4] | 53.6% | 68.8% | 0.7878 | 0.005 |
| V2 logistic, full (academic) | 1.7471 [1.7274, 1.7666] | 32.8% [31.5, 34.2] | 53.8% | 69.7% | 0.7825 | 0.003 |

The V1 row reproduces V1's published test log loss (1.785) from its saved predictions.

### Paired comparisons (same races)
| Comparison | Δ log loss [95% CI] | Δ winner accuracy [95% CI] |
|---|---|---|
| **Primary − V1** | **−0.0433** [−0.0513, −0.0350] | **+1.2 pts** [+0.2, +2.1] |
| **Secondary (no market) − V1 (with morning line)** | **−0.0271** [−0.0398, −0.0148] | +0.3 pts [−1.1, +1.7] |
| Primary − V2 logistic | −0.0053 [−0.0109, +0.0005] | +0.0 pts [−0.8, +0.9] |
| V2 logistic − V1 | −0.0380 [−0.0450, −0.0305] | +1.2 pts [+0.3, +2.1] |
| Primary − calibrated morning line | −0.0606 [−0.0709, −0.0504] | +1.2 pts [+0.2, +2.2] |
| Secondary − calibrated morning line | −0.0445 [−0.0596, −0.0297] | +0.4 pts [−1.0, +1.7] |
| Primary − secondary | −0.0162 [−0.0240, −0.0081] | +0.8 pts [−0.2, +1.8] |

### Calibration (deciles of predicted probability → observed win rate)
- **Primary:** 1.7% → 1.0%, 3.1 → 3.0, 4.5 → 5.3, 6.3 → 5.9, 8.2 → 8.4, 10.6 → 10.3, 13.5 → 13.4, 17.3 → 17.9, 23.1 → 23.6, 37.6 → 37.1. Well calibrated; only the lowest decile is over-predicted.
- **Secondary:** 1.6 → 1.2, 3.2 → 3.4, 4.8 → 4.8, 6.4 → 6.3, 8.4 → 8.9, 10.6 → 10.1, 13.5 → 14.5, 17.3 → 17.1, 22.9 → 23.7, 37.3 → 35.9.

### By distance, surface and race category (race log loss: primary / V1 / secondary)
| Segment | Races | Primary | V1 | Secondary |
|---|---|---|---|---|
| Sprint | 3,039 | 1.7328 | 1.7749 | 1.7520 |
| Route | 1,718 | 1.7577 | 1.8031 | 1.7684 |
| Dirt | 3,492 | 1.7055 | 1.7487 | 1.7179 |
| Synthetic | 757 | 1.8335 | 1.8733 | 1.8498 |
| Turf | 508 | 1.8547 | 1.9040 | 1.8964 |
| Claiming | 1,871 | 1.7578 | 1.7994 | 1.7687 |
| Allowance | 1,075 | 1.7231 | 1.7626 | 1.7307 |
| Maiden claiming | 741 | 1.7423 | 1.7964 | 1.7483 |
| Maiden special weight | 644 | 1.7759 | 1.8143 | 1.8021 |
| Stakes | 280 | 1.6738 | 1.7179 | 1.7558 |
| Starter | 146 | 1.6516 | 1.7090 | 1.6791 |

### By track (12 largest; race log loss, primary / V1)
GP 307 races 1.733 / 1.775 · DED 299 1.721 / 1.809 · AQU 273 1.810 / 1.848 · MVR 273 1.668 / 1.729 · CMR 266 1.511 / 1.613 · LRL 266 1.863 / 1.874 · WO 253 1.828 / 1.872 · RP 244 1.760 / 1.806 · PRX 240 1.823 / 1.842 · CT 217 1.581 / 1.636 · FG 216 1.797 / 1.868 · CD 202 1.830 / 1.869. **The primary model is better at all 12.** Per-track samples are small, so individual track differences are not significant.

### Oaklawn Park (80 races, December 2023)
| Model | Log loss [95% CI] | Winner [95% CI] | Top-3 |
|---|---|---|---|
| V1 logistic | 2.0027 [1.835, 2.175] | 30.0% [20.0, 40.0] | 56.2% |
| Calibrated morning line | 2.0261 [1.820, 2.241] | 32.5% [22.5, 42.5] | 53.7% |
| V2 primary | 2.0103 [1.821, 2.212] | 25.0% [16.3, 35.0] | 58.8% |
| V2 secondary | 2.0441 [1.880, 2.218] | 23.7% [15.0, 33.8] | 55.0% |

Primary − V1 at Oaklawn: Δ log loss +0.0076 [−0.0645, +0.0824]. **No Oaklawn improvement can be claimed.** On 80 races the intervals are about ±10 points, and V2 picked 4 fewer winners than V1. The development folds had no Oaklawn races after the May meet closed. A real Oaklawn verdict still needs about 1,000 later, unseen Oaklawn races.

## 4. Conclusions
- **V2 improves on V1 on identical races.** The primary model lowers race log loss by 0.043 (interval −0.051 to −0.035), raises winner accuracy by 1.2 points (31.7% → 32.8%, interval +0.2 to +2.1) and raises top-2 coverage by 1.7 points. The development result (−0.051) held up, slightly smaller, on the test months.
- **Without any market information**, V2 still beats V1 *with* the morning line (−0.027 log loss).
- **CatBoost against logistic regression on the same V2 features:** −0.005, interval [−0.011, +0.0005]. Most of the gain comes from the features, not the model family.
- **Calibration is good** (ECE 0.004). No temperature scaling is applied.
- **Oaklawn:** no evidence of improvement (80 races).

## 5. Research artifacts and reproducibility
- **Saved files:** pickled model wrappers (preprocessing included), CatBoost `.cbm` files, feature lists (`*_features.json`), `FROZEN.json` (selection, leakage audit, hashes) and `test_results.json`. All are outside the repository and OneDrive. They are trained on Equibase data, so they stay local and are never redistributed.
- **Reproducible inference:** every artifact reloaded from disk gives predictions identical to the in-memory model (checked during the freeze). Probabilities sum to 1 in every evaluated race (checked for every model on all 4,757 test races).
- **Training reproducibility (limitation):** CatBoost trained on the GPU is **not bit-reproducible between runs**. Refitting the chosen configurations gave development log loss 1.6847 against 1.6853 (primary) and 1.7032 against 1.7023 (secondary), but individual runner probabilities differed by up to 0.18–0.24. Logistic regression refits exactly. The frozen artifacts, not a retrain, are the reference models. A bit-reproducible retrain would need CPU training.

## 6. Limitations
- A second look at a previously scored test split (see the top).
- One year of data. The test months (November–December) differ in track mix from the rest of the year.
- Labels come from Equibase charts only, not independently verified.
- Scoring over actual starters is retrospective; true card-time probabilities would also have to handle horses that later scratch.
- Not a betting system. No final-odds comparison or profit test was made.
