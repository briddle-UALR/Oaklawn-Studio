# V2.12D racing-form model freeze

The freeze selects **CatBoost 42** for market-aware research, **CatBoost 37** for odds-free research, and **conditional logistic 42** as the statistical comparator. Each selection preserves its three existing chronological fold models. The May–October 2023 validation predictions cover 19,870 races and 141,348 verified starters on a shared cohort with usable morning lines for every starter. November–December stayed closed to model evaluation.

## Artifacts and scoring

- Local freeze directory `%LOCALAPPDATA%/OaklawnTabNet/v2_development/models/v212d_form_research_freeze/`. The `FROZEN.json` SHA-256 is `bf65a417909ada8746da7c2addd6fa8d2edd4a1cac052f94354444516c7b86d0`.
- Use the ordered columns in `FROZEN.json` and the `equibase-pp-card-v1` extractor. The freeze records SHA-256 digests for the copied fold models and their score metadata, both baseline configurations, the extractor and feature definitions, the prepared dataset manifest, the original experiment report and the saved development predictions. [Feature definitions](V2_RACING_FORM_FEATURES.md)
- CatBoost uses native numeric missing values and binary log loss. Clip raw scores to ±50, apply sigmoid, then use the existing `race_share` normalization across the scoring field. Conditional logistic uses the fold's saved medians, means, scales and coefficients, followed by within-race softmax. Its preprocessing has clipping and extra missing indicators disabled. The morning-line baseline uses the fold's saved calibration exponent. The uniform baseline assigns `1 / field size`.
- CatBoost 37 uses the extractor's `odds_free` configuration. Each saved model's embedded features and metadata match the 37-column allowlist in order. Morning-line values, their field derivatives, historical odds and favourite flags are excluded. The extractor's odds invariance tests and the full serialized projection check support this result. The shared research cohort conditions eligibility on morning-line availability, so the study does not estimate performance on races with missing lines.
- No refit is required to freeze or display the saved fold results. A future single model fitted across all eligible development months would be a new artifact with a different training window. It would require separate approval. The fold models and their metrics remain the reference for this study.

## Paired development comparisons

Differences are model minus reference. Negative log-loss differences and positive top-pick differences favor the model. The 95% percentile intervals resample the same 19,870 races for both sides, using 2,000 draws and seed 42. The comparisons use the saved probabilities on the shared development cohort. The intervals describe that cohort after model selection and do not establish performance on independent races.

| Model | Reference | Δ race log loss [95% CI] | Δ top-pick accuracy, points [95% CI] |
|---|---|---:|---:|
| CatBoost 42 | Calibrated morning line | −0.0309 [−0.0341, −0.0277] | +0.67 [+0.30, +1.07] |
| CatBoost 42 | Uniform | −0.2443 [−0.2528, −0.2359] | +18.15 [+17.30, +18.93] |
| CatBoost 37 | Calibrated morning line | +0.0237 [+0.0164, +0.0313] | −2.06 [−2.76, −1.35] |
| CatBoost 37 | Uniform | −0.1896 [−0.1969, −0.1825] | +15.43 [+14.57, +16.23] |
| Conditional logistic 42 | Calibrated morning line | −0.0270 [−0.0311, −0.0230] | +0.79 [+0.41, +1.16] |
| Conditional logistic 42 | Uniform | −0.2404 [−0.2496, −0.2313] | +18.27 [+17.43, +19.06] |
| CatBoost 42 | Conditional logistic 42 | −0.0039 [−0.0068, −0.0010] | −0.12 [−0.49, +0.25] |
| CatBoost 42 | CatBoost 37 | −0.0546 [−0.0599, −0.0493] | +2.73 [+2.11, +3.35] |

## Verification

Two independent loads of each selected fold artifact reproduced the saved probabilities bit for bit across all 141,348 runners. Both baseline replays also matched exactly. The serialized odds-free projection matched across all 244,039 printed runner rows. All 22 targeted extractor, preparation, admission and entry-point audit tests passed.

The 35 V1 files, two source databases, nine V2.9 model artifacts and four V2.9 code hashes matched their protected baselines. The V2.9 manifest, evaluation lock and saved test report matched by hash. The freeze read development feature, outcome and prediction rows only. No model fitting or test evaluation ran.

## Inference rules for a future reviewed research view

1. **Printed field.** Use a complete, provenance-checked original Equibase past-performance XML snapshot available before race day. Compute field size, ranks, comparisons and market features once over the active printed entries. Keep advertised scratches, also-eligibles and main-track-only entries outside that active set. A score normalized over all active printed runners is a hypothetical conditional scenario in which that field starts. Label it accordingly and keep it separate from evaluated starter-conditioned probabilities.
2. **Confirmed starters.** Match the complete verified starter set to the frozen printed field by race, program number and verified registration identity. Select those runners' original features and normalize their scores over the confirmed set. Use verification only to establish membership. Finish, final odds and other race outcomes never enter feature generation. A starter outside the active printed field, including a drawn-in reserve, invalidates the whole starter-conditioned prediction.
3. **Late scratches.** Keep the original card feature values for every runner. Remove confirmed scratches from the scoring denominator and leave their probability blank with a scratch label. If another scratch is confirmed, refresh the denominator from the same printed snapshot. Preserve discarded or superseded scenarios for audit. If starter membership remains uncertain, withhold starter-conditioned probabilities.

## Frontend integration and refusal conditions

- Initial integration may display the saved May–October development predictions and comparisons after review. Resolve each race to its saved validation fold. Show the model, fold, card provenance, scoring field, research status and missing-data notices. Display outcomes separately after reveal. Resolve probability ties by numeric program number and then suffix, and display scores only after validating finite probabilities and a within-race sum of one.
- Refuse if the artifact digest, feature contract, column order, preprocessing or fold is missing or mismatched. Refuse unsupported uploads, incomplete or unverified card provenance, malformed or outcome-contaminated XML, inconsistent race identity or declared field count, unknown statuses, duplicate program numbers, ambiguous runner joins, unsupported race inputs or fewer than two eligible runners. Preserve contract-defined numeric missing values. Require usable printed morning lines for every runner in the selected scoring group when displaying a new market-aware scenario. Refuse a starter-conditioned score when any starter cannot be matched uniquely inside the printed field.
- Refuse November–December, out-of-fold races, new-race scoring and any production or wagering route at this review stage. Return the reason with no partial ranking. Keep artifacts and runner-level records local. Frontend integration is pending review.
