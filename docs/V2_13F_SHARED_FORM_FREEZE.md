# V2.13F shared racing-form candidate freeze

**CatBoost 24 is the primary academic research candidate. CatBoost 19 is the odds-free comparator.** The freeze contains both candidates for each of the three chronological development folds. The six models use the ordered V2.13D shared features, numeric NaNs and CatBoost's embedded `Min` missing-value mode. There is no external imputation or scaling. The frozen scoring contract clips raw logits to ±50, applies a sigmoid and then normalizes within the scoring roster.

## Validation and integrity

Two independent reloads of each model reproduced all **141,348 saved validation starter probabilities across 19,870 races** bit for bit. Saved metrics, calibration bins and paired intervals were verified. The matched V2.12 results use identical race, program, fold and winner keys.

| Candidate | Equibase race log loss | Winner | Top-2 | Top-3 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost 24 | 1.7135 | 33.05% | 54.48% | 70.08% | 0.7838 | 0.0019 |
| CatBoost 19 | 1.8481 | 24.49% | 44.26% | 60.37% | 0.8265 | 0.0038 |

CatBoost 24 improved on the calibrated morning line by 0.0038 log-loss points (paired 95% CI 0.0015 to 0.0060). Against their saved V2.12 counterparts, CatBoost 24 had 0.0271 higher loss (95% CI 0.0241 to 0.0301), and CatBoost 19 had 0.1070 higher loss (95% CI 0.1008 to 0.1126). These estimates describe the Equibase development cohort.

The freeze is stored under `%LOCALAPPDATA%/OaklawnTabNet/v2_development/models/v213f_shared_form_freeze/`. Its `FROZEN.json` SHA-256 is `36bdb806c96b25fda73c76d3f18c664402db0409b733ae8bc602b2eb7ecdc24e`. It pins the six model files, their metadata, the PDF input audit, the feature code, the development dataset, owner authorization and V2.13E report and predictions. Existing protected artifacts, databases, evaluation locks and admission code matched their recorded hashes. Targeted tests finished with 72 passes and two skips.

## DRF feature-only audit

All three PDFs yielded the ordered shared feature inputs for 30 races and 311 published programs. Every program had a usable morning line, and 233 had all 24 fields present. Both candidates had seen the same combination of missing columns for 310 of the 311 programs in each training fold. One program in Nov 28 race 7 had no latest printed finish score and no three-line finish trend, a joint pattern absent from every training fold. CatBoost records native handling for each missing field individually. That behavior and the observed training patterns establish feature-level evidence only. DRF predictive accuracy and calibration require separate outcome validation.

| Feature | DRF 2026 Oaklawn | Equibase 2023 Oaklawn | Equibase 2023 all tracks |
|---|---:|---:|---:|
| Median published roster size, runner-weighted | 11 | 10 | 8 |
| Median days since latest printed line | 43 | 28 | 27 |
| Median days since latest workout | 8 | 11 | 14 |
| Maximum days since latest workout | 231 | 94 | 98 |
| Missing 30-day workout count | 1 / 311 | 627 / 5,452 | 58,699 / 251,746 |
| Median morning-line implied probability | 9.1% | 9.1% | 14.3% |

The [shared feature contract](V2_13D_SHARED_FORM_FEATURES.md) normalizes nominal distance, historical finishing position, workout dates and fractional morning-line odds. Equibase contributes its printable finish point of call. DRF contributes the printed finish column. The latter can differ after result revisions, and visible running lines and workouts can cover different windows. Published rosters, field composition, dates and provider all differ between these samples and the Equibase cohort. The audit records per-feature missingness and distributions, plus per-race joint missingness by candidate and fold. No PDF predictions were generated.

## PDF eligibility and model routing for frontend review

PDF inference stays disabled. A future eligible path requires explicit academic authorization for the source, independent DRF outcome validation, and an approved frozen artifact. Require the original supported positioned DRF PDF, recorded provenance, a reviewed complete published roster with unique programs, valid card and runner fields, and a reviewed policy for missing or out-of-support features.

1. Route to **CatBoost 24** when the shared features are compatible and every published program has a valid morning line. Compute market rank and share over that same roster.
2. Route the whole race to **CatBoost 19** when a shared odds-free row can be built for every published program and morning lines are absent or incomplete.
3. Refuse when source or roster provenance is ambiguous, a required field is unreadable or incompatible, feature gaps or out-of-support profiles lack approved handling, or artifact or authorization checks fail. Return the reason and withhold probabilities.

Published-field features retain all visible programs, including published scratches and also-eligibles. Equibase validation normalized probabilities over verified actual starters. A future result normalized across the reviewed published field would be conditional on that roster starting and needs its own label. The freeze provides development fold artifacts for review, with no designated prospective fold or refit.
