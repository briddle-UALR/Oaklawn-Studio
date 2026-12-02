# V2.15C reduced model training

CatBoost 17 is the reduced morning-line research candidate. CatBoost 14 is the reduced odds-free comparator. Both are frozen for local research. The reduced models lost accuracy relative to their larger counterparts on several Equibase measures. CatBoost 17 matched the calibrated morning line on log loss within the paired interval. Independent DRF predictive accuracy remains unvalidated.

## Academic admission

The owner confirmed that Equibase supplied the original dataset directly for academic research and authorized fitting the reduced 14- and 17-feature models within that permission. Independent written licensing evidence was not verified. The admission applies to the local, inactive Equibase study from January through October 2023.

| Pinned input | SHA-256 |
|---|---|
| Reduced dataset manifest | `e1fb1e072298c2430c68a5e867247a07784fddf7442bd2f0ad5551b6c5a1948b` |
| Odds-free features | `f0a826058ecb91be1c8327a82ee5e2fd1dded601a73d016b205dd27f327c7c2d` |
| Morning-line features | `da4af455c27af7d637a913dba8d505f0dac0515d8348aefd11e8c220862603f7` |
| Verified outcomes | `7ea12164fffa4ea2b3a17f27666156178a6e57ad5229e8537d25d78a745a81c0` |
| Owner confirmation record | `1ab0129721b6db90943d33d9f1b9b6cda374c1f070d20e3bd75e0e9dc79b7e84` |

The owner record is at `%LOCALAPPDATA%/OaklawnTabNet/v2_development/evidence/v215c_owner_authorization.json`. Admission reverified the prior source authorization, matched both reduced files to the shared projection, and preserved published-field features and verified actual-starter labels.

## Matched development results

All six fits used one fixed CatBoost configuration on the NVIDIA RTX 3050 Ti. The expanding folds trained through April, June, and August, then validated in May–June, July–August, and September–October respectively. The comparison covers the identical 19,870 held-out races and 141,348 verified starters. Brier is the mean per-race sum of squared probability errors. ECE is runner-level calibration error over ten probability-quantile bins.

| Arm | Winner | Top 2 | Top 3 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 15.69% | 30.44% | 45.47% | 1.93065 | 0.85020 | 0.00000 |
| Calibrated morning line | 33.18% | 54.38% | 69.95% | 1.71730 | 0.78457 | 0.00511 |
| Saved CatBoost 19 | 24.49% | 44.26% | 60.37% | 1.84808 | 0.82646 | 0.00377 |
| Saved CatBoost 24 | 33.06% | 54.48% | 70.08% | 1.71350 | 0.78379 | 0.00186 |
| CatBoost 14 | 23.71% | 42.96% | 59.11% | 1.85987 | 0.83014 | 0.00205 |
| CatBoost 17 | 32.93% | 54.30% | 69.96% | 1.71729 | 0.78494 | 0.00261 |

The highest probability bin averaged 27.97% predicted versus 27.34% observed for CatBoost 14 and 36.87% versus 36.49% for CatBoost 17. Uniform's runner-level ECE rounds to zero because predictions and observed rates aggregate by field size. The full bin tables are in the experiment report.

Paired differences below are reduced candidate minus baseline, with point estimates and 95% intervals from 1,000 paired race bootstrap draws. Top-k entries use percentage points. Lower log loss and Brier, and higher top-k differences, favor the reduced candidate.

| Pair | Winner | Top 2 | Top 3 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| 14 vs. uniform | +8.02 [7.24, 8.74] | +12.52 [11.64, 13.44] | +13.64 [12.69, 14.62] | −0.07078 [−0.07623, −0.06520] | −0.02006 [−0.02172, −0.01832] |
| 14 vs. 19 | −0.78 [−1.21, −0.34] | −1.30 [−1.81, −0.78] | −1.26 [−1.75, −0.75] | +0.01179 [0.00961, 0.01392] | +0.00368 [0.00292, 0.00444] |
| 17 vs. calibrated morning line | −0.24 [−0.51, 0.00] | −0.09 [−0.39, 0.19] | +0.01 [−0.26, 0.28] | −0.00001 [−0.00215, 0.00232] | +0.00037 [−0.00056, 0.00127] |
| 17 vs. 24 | −0.12 [−0.39, 0.17] | −0.19 [−0.48, 0.11] | −0.12 [−0.40, 0.15] | +0.00379 [0.00212, 0.00552] | +0.00115 [0.00047, 0.00187] |

The complete report and matched predictions are under `%LOCALAPPDATA%/OaklawnTabNet/v2_development/experiments/v215c_reduced_form_research/`. The report SHA-256 is `6b3ad0b25748662bd2dcee560a6fd28192872ebf590bee8ad9de5f1d495ffa66`.

## Freeze and feature-only acceptance

The inactive freeze is under `%LOCALAPPDATA%/OaklawnTabNet/v2_development/models/v215c_reduced_form_freeze/`. Its manifest SHA-256 is `6fadd5b781efcfdeb852c632f2cde9dfc8a61c74dcc4ea6741258ba3d76ecffe`. It pins all six fold artifacts, the ordered features, preprocessing, model versions, development predictions, feature ranges, fold-specific missingness and audit. Fold 3 is the most recent established configuration for each arm. Original versus reloaded scores matched exactly in every fold. A separate process also reproduced every saved development probability from the serialized artifacts.

The fresh feature-only audit verified all 10 December 4 races and 101 published programs against both configurations. Their observed numeric inputs were within the published Equibase development ranges and each joint missingness pattern occurred in all three training folds. No PDF predictions were generated.

One race in the earlier DRF compatibility audit contained a missing recent finish that was unsupported by both model arms in all folds. The entire race was refused to preserve the feature and published-roster contracts.

## Proposed prospective academic protocol

1. Before any DRF scoring, obtain separate authorization for the exact source and approved research use. Review independent DRF outcome validation on separately authorized historical cards and approve a specific frozen artifact and protocol. The December 4 sample retains its feature-only restriction unless separately authorized and approved.
2. Pre-register the tracks, card dates, accrual end and paired evaluation cohort before collecting predictions. Evaluate consecutive eligible races, record all refusals with reasons, and report coverage by card and model. Keep historical validation and prospective records in separate cohorts.
3. Before the first race starts, lock the authenticated original pre-race document, complete reviewed published program roster and race inputs. Log their hashes, track, race date, race number, model hash, configuration and UTC generation timestamp. Select CatBoost 17 when all published programs have supported morning-line and shared inputs. An approved CatBoost 14 fallback may cover a whole race when market coverage is incomplete and all shared inputs are supported. Block a race when any runner fails the documented compatibility or identity checks. Save immutable full-field win probabilities, deterministic rankings and, when available, the normalized printed morning-line comparator. Outcomes play no part in prediction.
4. In a later session, use official result documents to reconcile track, date, race, program and horse identities, starters, scratches and winners. Keep the originally published forecast and its probabilities intact. For verified single-winner starter-only evaluation, restrict the saved vector to the reconciled starter roster and renormalize it. Apply the same rule to the comparator. Flag unresolved identities, unlisted starters, void races and dead heats, retain the original record, and report them outside primary metrics.
5. On the common reconciled cohort, report winner accuracy, top-2, top-3, race log loss, Brier, calibration bins and paired race-bootstrap intervals against the printed morning line where available. Track pending, completed and ineligible records separately and report missing outcomes and all exclusions.

Targeted checks finished with 37 passes and two skips. Protected models, contracts, the two original source databases and the retrospective evaluation lock matched their recorded hashes.
