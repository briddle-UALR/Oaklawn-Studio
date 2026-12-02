# V2.13E shared racing-form research

The study compares uniform and calibrated morning-line baselines, conditional logit with 19 and 24 columns, and CatBoost with 19 and 24 columns. The two configurations use the [V2.13D shared feature contract](V2_13D_SHARED_FORM_FEATURES.md) and the same verified actual-starter races. A race enters the comparison only when every actual starter has a usable morning line.

| Fold | Training | Validation |
|---|---|---|
| 1 | January–April 2023 | May–June 2023 |
| 2 | January–June 2023 | July–August 2023 |
| 3 | January–August 2023 | September–October 2023 |

The builder computes features over each published roster, then joins the pinned and chart-verified starter groups by race and program. Published nonstarters contribute to field features. Only verified starters enter the loss, and probabilities sum to one over those starters. The DRF PDFs remain compatibility samples.

The comparison uses training-fold imputation and standardization for conditional logit and native missing-value handling for CatBoost. It calibrates the morning-line baseline on the training fold and uses one fixed CatBoost parameter set. It reports calibration and paired race-bootstrap intervals, and matches saved V2.12 predictions on complete starter groups, labels and fold. Conditional logit importance uses absolute standardized coefficients. CatBoost importance uses PredictionValuesChange. Complete-input race slices require every actual starter to have all features in the named configuration.

## Dataset validation

The replay checked 3,855 archived Equibase cards. Both feature files contain **251,746 published programs across 30,301 races**, and their shared columns agree exactly. The chart check verified **209,974 starters across 29,065 races**. The common comparison cohort contains **209,816 starters across 29,040 races** after excluding 25 races with incomplete starter morning lines. The common starter keys and winner labels agree with V2.12.

The most frequently missing inputs in that common cohort are 30-day workout count (49,937 rows), near-distance mean finish (34,576), and 90-day printed-line count (30,225). The validated manifest lists missing values for every feature before and after the starter join. Its SHA-256 is `52be25f5ab0620bfc3ba8974cb76d0cacfb4b1b4e4bbac5df67eb0d3fa413f6a`.

## Academic authorization

The owner confirmed that Equibase supplied the original dataset directly for academic research and that the 19- and 24-feature experiments continue that project within the scope of the original academic permission. This records the owner's confirmation. Independent written licensing evidence has not been verified. The local authorization record pins the exact prepared manifest and the hashes of both feature files and the outcomes file. V2.12 retains its original admission.

## Analytical uniform baseline

The 19,870 validation races and 141,348 starter rows matched the saved V2.12 predictions on race, program, fold and winner label. The uniform baseline assigns equal probability to each verified starter without fitting and reproduces the saved V2.12 uniform predictions to floating-point precision.

| Race log loss | Winner accuracy | Top-2 | Top-3 | Race Brier | ECE |
|---:|---:|---:|---:|---:|---:|
| 1.9307 | 15.69% | 30.44% | 45.47% | 0.8502 | <0.0001 |

The local report under `experiments/v213e_uniform_reference/report.json` includes calibration, track and completeness slices, and paired intervals against the saved uniform baseline. Rankings break uniform ties by program number and suffix.

## Development results

All six comparisons use the same 19,870 held-out development races and 141,348 verified starters. The run reused the saved uniform probabilities. CatBoost used the GPU in each of its six fits.

| Model | Race log loss | Winner accuracy | Top-2 | Top-3 | Race Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated morning line | 1.7173 | 33.18% | 54.38% | 69.95% | 0.7846 | 0.0051 |
| Conditional logit 19 | 1.8610 | 23.62% | 42.64% | 59.03% | 0.8302 | 0.0039 |
| Conditional logit 24 | 1.7194 | 33.17% | 54.58% | 69.95% | 0.7845 | 0.0082 |
| CatBoost 19 | 1.8481 | 24.49% | 44.26% | 60.37% | 0.8265 | 0.0038 |
| CatBoost 24 | 1.7135 | 33.05% | 54.48% | 70.08% | 0.7838 | 0.0019 |

CatBoost 24 led on log loss and Brier score. Its paired log-loss difference against the calibrated morning line was **−0.0038** (95% CI **−0.0060 to −0.0015**). CatBoost 19 led the odds-free models by **−0.0129** against conditional logit 19 (95% CI **−0.0159 to −0.0098**).

| Matched model comparison | V2.12 log loss | V2.13E minus V2.12 | Paired 95% CI |
|---|---:|---:|---:|
| Calibrated morning line | 1.7173 | 0 to displayed precision | Equivalent to floating-point precision |
| Conditional logit 19 vs 37 | 1.7471 | +0.1139 | +0.1069 to +0.1207 |
| Conditional logit 24 vs 42 | 1.6903 | +0.0291 | +0.0257 to +0.0323 |
| CatBoost 19 vs 37 | 1.7410 | +0.1070 | +0.1008 to +0.1126 |
| CatBoost 24 vs 42 | 1.6864 | +0.0271 | +0.0241 to +0.0301 |

The report covers 93 tracks. Oaklawn had 27 validation races, with log loss of 1.8585 for CatBoost 19, 1.8820 for CatBoost 24, and 1.9206 for the morning-line baseline. CatBoost 19 averaged 1.7685 over 2,167 complete-input races and 1.8578 over 17,703 races with missing inputs. CatBoost 24 averaged 1.6434 over 2,157 complete-input races and 1.7220 over 17,713 races with missing inputs.

The leading CatBoost 19 inputs averaged across folds were printed-form rank, published field size and mean finish score over the last three lines. CatBoost 24 and conditional logit 24 led with the three morning-line values. Conditional logit 19 led with sex indicator, three-line mean finish score and latest finish score.

The local `experiments/v213e_shared_form_research/report.json` contains per-fold results, reliability bins, all track and completeness slices, feature importance, and paired 95% intervals for log loss, winner accuracy, top-2, top-3 and Brier. The targeted suite completed with 59 passes and two skips. Protected hashes and all new artifact hashes matched. Model selection is pending review.

## Local workflow

Run `tools/v213e_form_dataset.py` with the pinned V2.12C dataset, V2.9 frozen manifest and upstream development manifest, protected Equibase database, pinned V2.12 replay, PP archive and a fresh local output directory. The manifest records feature parity, source admission, missing counts and file hashes.

`tools/v213e_form_research.py` checks the pinned owner record at `evidence/v213e_owner_authorization.json`, the dataset hashes and the saved V2.12 prediction receipt before fitting. Study files stay in the local V2 development directory, outside the repository and OneDrive.
