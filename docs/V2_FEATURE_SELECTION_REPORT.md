# V2.6 feature selection report

Run `v2_batch2_20261201T172757Z` on dataset `v2_feature_dataset_dfad371ab5b6`. Code: `tools/v2_model_lab.py` and `tools/v2_experiments.py` (stage `v26`). All figures are aggregates from development data (January–October 2023). **The November–December test split was not loaded.**

## Protocol
| Fold | Train | Validate | Inner split (selection only) |
|---|---|---|---|
| F1 | Jan–Apr | May–Jun | Jan–Feb → Mar–Apr |
| F2 | Jan–Jun | Jul–Aug | Jan–Apr → May–Jun |
| final | Jan–Aug | Sep–Oct (V1's validation period) | Jan–Jun → Jul–Aug |

Selection is **nested and uses training data only**. Within each fold's training period:
1. Filter on the inner training months: drop near-constant columns (one value in more than 99.8% of rows), columns more than 98% missing, and redundant pairs with |r| ≥ 0.95.
2. Fit the evaluator on the inner training months.
3. Rank the filtered features by permutation importance (increase in race log loss) on the inner validation months.
4. Choose each configuration's size from its target range by inner-validation log loss.

The fold's own validation months are only scored. Imputation, clipping and scaling come from training rows only.

**Evaluator:** logistic regression with C = 1, median imputation, clipping to training quantiles (0.5–99.5%), missing-value indicators, standardization, and race-share normalization. The V1-exact baseline (no clipping or indicators) is reported separately. **It reproduces V1's saved validation result to every digit**: log loss 1.7364852, top pick 33.709%, 6,556 races.

**Selectable pool:** the 212 card-time `enhanced` features, minus 5 originals superseded by corrected columns (`class_rating_today` → `class_rating_today_v2`; the four overlapping race-type flags → the seven `cat_` categories), giving **207**. Chart-sourced `pt_` features are in no configuration (owner decision). The 41 starter-derived features are allowed only in the separate retrospective configuration.

## Configurations and results
Race log loss is the primary metric (lower is better). F1 and F2 are the rolling development folds; final is Sep–Oct.

| Configuration | Features | F1 | F2 | final | final top pick | final top-3 | final Brier |
|---|---|---|---|---|---|---|---|
| Calibrated morning line (p ∝ ML^α, α ≈ 1.29) | 1 | 1.7085 | 1.7236 | 1.7577 | 32.7% | 68.5% | 0.7915 |
| V1 exact (original 49) | 49 | 1.6866 | 1.6974 | **1.7365** | 33.7% | 69.2% | 0.7830 |
| original_49 (V2 preprocessing) | 49 | 1.6867 | 1.6976 | 1.7357 | 33.6% | 69.4% | 0.7832 |
| core | 30 | 1.6790 | 1.6848 | 1.7178 | 34.1% | 69.9% | 0.7774 |
| optimized | 60 | 1.6613 | 1.6637 | 1.6967 | 34.4% | 70.2% | 0.7715 |
| extended | 100 / 75 / 100 | 1.6565 | 1.6613 | 1.6938 | 34.5% | 70.4% | 0.7708 |
| full enhanced pool | 207 | **1.6550** | **1.6604** | **1.6908** | 34.4% | 70.6% | 0.7698 |
| original_49, no market | 47 | 1.7583 | 1.7555 | 1.8015 | 29.8% | 65.6% | 0.8050 |
| core, no market | 28 | 1.7292 | 1.7203 | 1.7550 | 32.2% | 67.8% | 0.7894 |
| optimized, no market | 60 | 1.6890 | 1.6775 | 1.7138 | 33.6% | 69.6% | 0.7772 |
| extended, no market | 100 / 75 / 100 | 1.6874 | 1.6745 | 1.7099 | 33.6% | 70.3% | 0.7758 |
| full pool, no market | 197 | 1.6800 | 1.6727 | 1.7083 | 34.0% | 70.2% | 0.7755 |
| *Retrospective post-time (adds 41 actual-starter features)* | 248 | 1.6558 | 1.6599 | 1.6899 | 34.5% | 70.6% | 0.7693 |

**Findings**
- Every V2 configuration beats V1 on all three folds. On the final fold the full pool improves race log loss by **0.046** and the optimized 60 by **0.040**.
- **Feature count helps up to a point, then flattens.** Extended (75–100) is within 0.003 of the full pool, and optimized (60) within 0.006. Optimized chose 60, the top of its 40–60 range, on every fold, so this logistic model still gains from more features at that size.
- **No-market models:** removing every morning-line and odds input costs about 0.017 with V2 features (1.6908 → 1.7083), against 0.065 with V1's (1.7365 → 1.8015). The no-market V2 model (1.7083) is better than V1 *with* the morning line.
- **Actual-starter information adds almost nothing:** the retrospective configuration improves log loss by only 0.0009 on the final fold. The card-time features do not depend on knowing the late scratches.

## Filtering (training data only)
| Fold | Pool | Kept | Near-constant | Redundant (\|r\| ≥ 0.95) |
|---|---|---|---|---|
| F1 | 207 | 166 | 11 | 30 |
| F2 | 207 | 173 | 7 | 27 |
| final | 207 | 175 | 9 | 23 |

**Near-constant (final fold):** history_known, ml_known, ml_missing, surface_unknown, hist_unverified, hist_starts_without_lines, trainer_unknown, cat_other, cf_main_track_only. They describe very rare cases (28 unverified rows, 0.2% missing morning lines) and stay in the dataset.

**Redundant (final fold):**
- `class_rating_today_v2` ~ `avg_speed_last_3`
- the history-status indicators ~ `first_time_starter`
- `nf_last` ~ `last_finish_fraction`
- `cf_ml_share` ~ `morning_line_implied`
- `cf_field_size` ~ `field_size`; `cf_post_rank` ~ `post_position`
- several jockey and trainer window pairs (for example 90d ~ 60d)
- the Oaklawn-only person rates ~ the general track rates

The filter keeps the earlier column in pool order, so V1 originals win ties against their V2 duplicates. Nothing was deleted from the dataset.

**Missingness:** no feature exceeded the 98% missing limit. The most-missing selectable features are `claim_change_log` (51%, non-claiming races) and `log_claim_price` (43%), both structural.

## Feature-group value
### Leave one group out (log-loss increase when the group is removed from the filtered pool; + = the group helps)
| Group | F1 | F2 | final |
|---|---|---|---|
| race_relative (card field) | +0.0174 | **+0.0207** | **+0.0224** |
| morning_line | **+0.0275** | +0.0127 | +0.0171 |
| workouts | +0.0074 | +0.0060 | +0.0061 |
| horse_performance | +0.0028 | +0.0031 | +0.0060 |
| race_class | +0.0027 | +0.0037 | +0.0049 |
| track_surface | +0.0017 | +0.0031 | +0.0032 |
| speed_consistency | +0.0008 | +0.0028 | +0.0027 |
| jockey | +0.0008 | +0.0020 | +0.0014 |
| trainer | +0.0004 | −0.0004 | +0.0004 |
| missing_indicators | −0.0000 | −0.0003 | −0.0002 |

### Incremental contribution (final fold, groups added in order of value)
| Added | Features | Log loss | Without market |
|---|---|---|---|
| race_relative | 31 | 1.7537 | 1.7537 |
| morning_line | 38 | 1.7172 | (not added) |
| workouts | 51 / 44 | 1.7124 | 1.7469 |
| horse_performance | 85 / 78 | 1.7024 | 1.7316 |
| race_class | 101 / 94 | 1.6984 | 1.7209 |
| track_surface | 128 / 121 | 1.6959 | 1.7162 |
| speed_consistency | 141 / 134 | 1.6931 | 1.7127 |
| jockey | 156 / 149 | 1.6917 | 1.7097 |
| trainer | 172 / 165 | 1.6913 | 1.7085 |
| missing_indicators | 177 / 170 | 1.6915 | 1.7086 |

**Most valuable groups:** card-field race-relative comparisons, the morning line, workouts and horse form. Jockey and trainer statistics add little once the race-relative jockey and trainer comparisons are present. Explicit missing-data indicators add nothing to this logistic model: its own indicators and the history-status columns already carry that information.

### Permutation importance (feature level, mean over folds)
Top 15: `speed_best_minus_last`, `morning_line_implied`, `cf_ml_rank_pct`, `last_speed`, `cf_jockey_vs_field`, `cf_last_class_vs_field`, `odds_implied_avg3`, `post_position`, `surface_win_pct`, `last_finish_fraction`, `cf_post_norm`, `log_days_since_last`, `cf_ml_vs_best_rival`, `speed_best_minus_avg`, `cf_trainer_vs_field`.

## Stability
- Spearman correlation of feature importance between folds: F1–F2 0.63, F1–final 0.59, F2–final 0.78.
- Coefficient sign agrees on all three folds for 81% of the 171 features present in all of them.
- Only 6 features had zero or negative importance on every fold.
- Optimized lists: 35 features were chosen on every fold, and 47 on both F2 and final.

## Configurations carried into V2.7–V2.8
All selections use only the respective fold's training data. The lists are saved in the run folder (`final_selected_features.json`).

| Name | Final-fold size | Groups (final, with market) |
|---|---|---|
| core | 30 | Fixed list (see the feature dictionary) |
| optimized | 60 | race_relative 15, horse_performance 10, track_surface 6, speed_consistency 6, jockey 5, morning_line 5, workouts 5, race_class 4, trainer 3, missing 1 |
| optimized_noml | 60 | race_relative 14, horse_performance 9, track_surface 8, jockey 7, speed_consistency 7, race_class 5, workouts 5, trainer 4, missing 1 |
| extended / extended_noml | 100 | |
| enhanced / enhanced_noml | 207 / 197 | |

**No-market configurations** remove every direct and derived market input: `morning_line_implied`, `ml_known`, `ml_missing`, `ml_share`, every `cf_ml_*` and `rr_ml_*` column, and **past-race final odds** (`odds_implied_last`, `odds_implied_avg3`, `favorite_last`). Earlier races' odds are market information too, so they are removed even though they are pre-race. A unit test refuses any market column in a `_noml` configuration.

## Leakage review
- Preflight: no primary feature is chart-sourced or depends on actual starters (41 features are classified retrospective-only), and the forbidden-column check is clean.
- The dataset build re-ran the truncation test (rows up to 2023-06-30 rebuilt without later data: 0 of 214 V2 columns differ) and the same-day flip test (0 cells change).
- The card-entry recomputation matches every starter row's own values (0 mismatches on six checked values).
- The retrospective configuration's tiny gain (0.0009) is direct evidence that the card-time race-relative features are not proxies for late scratches.
