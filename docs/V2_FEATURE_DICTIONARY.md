# V2 feature dictionary

Every V2 feature for the Equibase 2023 academic dataset, built by `tools/v2_feature_builder.py`. Hong Kong rows are not touched by V2.

**Prediction time** is unchanged from V1: post time on race day, after scratches. The rules for when information counts are:

| Source | When it counts |
|---|---|
| Card fields (post, weight, morning line, class rating, race type, surface, course) | The card for this race, written before race day (`card_known_as_of`) |
| Past-performance lines and workouts | Dated **before** `card_known_as_of` **and** first seen no later than race day (V1's rule, unchanged) |
| Official charts (jockey, trainer, post-position statistics) | Race dates **strictly before** race day. Earlier races on the same card never count |
| Race-relative values | Pre-race values of the other runners that started in the same race (V1's scoring set) |
| `pt_` features | Announced before the race, but readable here only from the official chart. Kept in a separate configuration (see below) |

**Smoothing constants** were fixed a priori and never tuned on any split. The prior win rate is `P0 = 0.125`. Pseudo-counts are 5 starts for a horse's career, 3 for a horse's sub-records (shrunk toward its career rate), 30 for jockeys and trainers, 10 expected wins for actual/expected ratios, and 20 expected wins for post-position bias.

**Missing values** stay `NaN` in every V2 column. The indicators in V2.1 say why a value is missing, and the model stage chooses the imputation. V1's training pipeline imputes the median, which turns a debut runner's missing "days since last start" into 27 days. The indicators make that distinction visible.

## Batch 2 changes (builder version 2)
- **Card-time race field (`cf_`).** Batch 1's race-relative features are computed over the horses that actually started. That reveals late scratches, so they now count as **retrospective post-time** features (41 columns: every `rr_*`, plus `field_starters`, `card_minus_starters`, `ml_share`, `post_rank`, `post_norm`, `post_rail`, `post_outside_quarter`, `rr_known_speed_share`, `field_early_speed_others`, `lone_early_speed`, `post_bias_ae_smoothed`, `post_bias_starts` and `track_post_cell_lt_100`). They appear only in `retro_post_time_enhanced`.
- **Card-time replacements** are computed over the field printed on the card: entries with no scratch, also-eligible (`A`) or main-track-only (`M`) code, which is V1's `field_size`. Every entry gets its values under the same history rules. A starter outside the card field (also-eligible or main-track-only) is compared with the whole field.
  - `cf_{speed,best_speed,last_class,class_today,weight,form,career_win,jockey,trainer,jockey_90d,ml,early_pos}_rank_pct` and `_vs_field`
  - `cf_{speed,best_speed,class_today,ml}_vs_best_rival`
  - `cf_ml_share` (the card field's shares; starters' shares sum to less than 1 when an entry scratches)
  - `cf_field_size`, `cf_post_rank`, `cf_post_norm`, `cf_post_rail`
  - `cf_field_early_speed_others`, `cf_lone_early_speed`, `cf_known_speed_share`
  - `cf_also_eligible`, `cf_main_track_only`
  - `cf_post_bias_ae_smoothed`, `cf_post_bias_starts`
- **`pt_` features** are in no configuration (owner decision).
- **`core`** now uses the card-field versions (`cf_ml_share`, `cf_post_norm`, `field_size`, `cf_weight_vs_field`, `cf_speed_*`, `cf_last_class_vs_field`, `cf_post_bias_ae_smoothed`).
- **Superseded originals** (`class_rating_today`; `is_claiming`, `is_maiden`, `is_stakes`, `is_allowance`) stay in `original_49` but are left out of the V2.6 selectable pool in favour of `class_rating_today_v2` and the `cat_` categories.
- **Selected configurations** (`optimized`, 60; `extended`, 75–100; and their `_noml` versions) are listed in the run folder and described in [V2_FEATURE_SELECTION_REPORT.md](V2_FEATURE_SELECTION_REPORT.md). The `_noml` versions remove every morning-line input and past-race final odds.

The tables below describe batch 1. Where a batch-1 configuration conflicts with this section, this section applies.

## Configurations

| Name | Columns | Use |
|---|---|---|
| `original_49` | The 49 V1 features, values unchanged (checked byte-equal on write) | Baseline and regression check |
| `core` | 30 | Compact, low-redundancy set for logistic regression and quick experiments |
| `enhanced` | 49 original + all V2 features except helpers and `pt_` | Main V2 candidate |
| `enhanced_with_post_time` | `enhanced` + `pt_` features | Only if the owner accepts chart-sourced race-day conditions |

Helper columns (`jh_wins`, `th_wins`, `dist_cat_wins`, `wet_wins`) are raw counts kept for auditing. Their smoothed rates are the features.

### `core` (30)
`ml_share`, `ml_missing`, `post_norm`, `field_starters`, `distance_furlongs`, `is_turf`, `is_synthetic`, `horse_age`, `is_female`, `rr_weight_vs_field`, `hist_first_time_starter`, `log_days_since_last`, `career_win_smoothed`, `rr_speed_vs_field`, `rr_speed_rank_pct`, `rr_speed_vs_best_rival`, `speed_missing`, `speed_trend`, `nf_avg3`, `rr_last_class_vs_field`, `jockey_all_win_smoothed`, `trainer_all_win_smoothed`, `post_bias_ae_smoothed`, `surface_lines_nf_avg`, `distance_win_smoothed`, `early_pos_avg5`, `works_last_30d`, `work_record_missing`, `log_purse`, `is_maiden`.

These were chosen by domain reasoning and the train-split redundancy audit, and **not** by any model score. `class_rating_today` and `best_speed_last_5` were left out because their |r| with `avg_speed_last_3` is ≥ 0.91 on the training split. A first draft included `surface_win_smoothed` and `jockey_90d_win_smoothed`; the train-split check showed |r| = 0.93 with `career_win_smoothed` and 0.94 with `jockey_all_win_smoothed`, so they were replaced by `surface_lines_nf_avg` (max |r| 0.69) and `post_bias_ae_smoothed` (max |r| 0.03). No pair in `core` has |r| ≥ 0.9 on the training split.

## V2.1: cleanup and missing-data indicators

| Feature | Definition | Notes |
|---|---|---|
| `hist_unverified` | 1 if the horse's identity is unverified (V1 rule) | 28 rows. All horse history stays unknown |
| `hist_first_time_starter` | 1 if verified with no lifetime starts | A debut runner, not missing data |
| `hist_has_lines` | 1 if verified with at least one usable past-performance line | |
| `hist_starts_without_lines` | 1 if verified with starts but no usable line | 0 rows in 2023 |
| `ml_missing` | No morning line printed | |
| `speed_missing` | Has lines but no speed figure | Separates "never ran" from "ran without a figure" |
| `class_rating_today_missing` | Not a debut runner, but no class rating on the card | |
| `work_record_missing` | Verified, but no published workout at all | `works_last_30d = 0` is ambiguous without this |
| `jockey_unknown`, `trainer_unknown` | Placeholder ID or one carrying two surnames (V1 rule) | |
| `claiming_price_missing` | Claiming race without a claim price on the card | |
| `class_rating_today_v2` | `class_rating_today / 10` | The card stores it in tenths on the speed-figure scale (see the audit). **Not** comparable with `last_class_rating`, which is a different measure |
| `field_starters` | Runners that actually started | V1's `field_size` counts card entries without a scratch flag and differs from this in many races |
| `card_minus_starters` | `field_size − field_starters` | Late scratches, or also-eligibles drawn in (can be negative) |
| `surface_unknown` | Card gives no surface | 0 rows in 2023, because the card always gives D or T. Unlike V1, the builder no longer maps unknown to dirt |
| `is_jump_race` | Card course `M` (hurdle) or `B` (timber) | 155 races. Explains every weight above 140 lb |
| `log_days_since_last` | `log(1 + days_since_last)` | |
| `layoff_60d` | 60+ days since the last start (NaN for debut runners) | |

## V2.2: horse performance (past-performance lines, full career)

| Feature | Definition |
|---|---|
| `nf_last`, `nf_avg3`, `nf_avg5` | Normalized finish `(finish − 1)/(starters − 1)`: 0 = won, 1 = last. Last start, mean of last 3, mean of last 5 |
| `nf_std5` | Standard deviation of the last 5 normalized finishes (consistency; needs 3) |
| `top3_rate_last5`, `wins_last5` | In-the-money share and wins in the last 5 starts |
| `beaten_lengths_last`, `beaten_lengths_avg3` | Lengths behind the winner at the finish (winner 0, capped at 30) |
| `odds_implied_last`, `odds_implied_avg3`, `favorite_last` | Final odds of **earlier** races as implied probability, and whether the horse was favourite last time |
| `speed_trend` | `last_speed − avg_speed_last_3` |
| `speed_best_minus_last`, `speed_best_minus_avg` | Distance below best recent form; spread of recent figures |
| `speed_change_last` | Last figure minus the one before |
| `speed_slope3` | Least-squares slope per start over the last 3 figures |
| `speed_std5`, `speed_figs_last5` | Spread of the last 5 figures; how many of the last 5 starts have a figure |
| `class_rating_avg3`, `class_rating_trend` | Past-line class ratings: mean of last 3; last minus that mean |
| `purse_change_log`, `claim_change_log` | Today's log purse / claim price minus last start's |
| `maiden_to_winners` | Last start was a maiden race; today is not |
| `claiming_move` | +1 dropped into claiming, −1 left claiming, 0 no change |
| `claimed_last` | Claimed out of the last start |
| `starts_last_90d`, `_180d`, `_365d` | Racing frequency |
| `gap_prev_start`, `second_off_layoff` | Days between the last two starts; 1 if this is the second start back from a 60+ day layoff |
| `distance_change_last`, `surface_switch` | Today minus last start's distance; surface differs from last start |
| `dist_cat_starts`, `dist_cat_win_smoothed` | Record in today's category (sprint < 8f, route ≥ 8f) |
| `surface_lines_starts`, `surface_lines_nf_avg` | Lines on today's surface; their mean normalized finish (last 10) |
| `career_win_smoothed` | Lifetime record from the card, shrunk toward `P0` |
| `surface_win_smoothed`, `distance_win_smoothed`, `track_win_smoothed` | V1's sub-records shrunk toward the horse's career rate |
| `wet_starts`, `wet_win_smoothed` | Record on off tracks (GD, SY, MY, SL, WF, HY, YL, SF, GS, FZ) from past lines |
| **Pace and running style** (points of call) | |
| `early_pos_last`, `early_pos_avg5` | Normalized position at the first call: 0 = leading, 1 = last |
| `early_behind_avg5` | Lengths behind the leader at the first call |
| `led_early_share5` | Share of the last 5 starts led at the first call |
| `late_gain_avg5` | First-call normalized position minus finish normalized position (> 0 = made ground) |
| `style_early`, `style_closer` | `early_pos_avg5 ≤ 0.25`; `≥ 0.6` |

## V2.3: jockey, trainer and workouts

| Feature | Definition |
|---|---|
| `{jockey,trainer}_{30d,60d,90d,all}_starts` | Chart starts in the window before race day (`all` reproduces V1's `jockey_starts` / `trainer_starts`) |
| `{jockey,trainer}_{30d,60d,90d,all}_win_smoothed` | Win rate shrunk toward `P0` with 30 pseudo-starts |
| `{jockey,trainer}_{90d,all}_ae_smoothed` | Actual / expected wins (expected = Σ 1/starters), shrunk toward 1 |
| `{jockey,trainer}_{90d,all}_top3_rate` | In-the-money rate (NaN with no starts) |
| `{jockey,trainer}_track_starts`, `_track_win_smoothed` | At this track, shrunk toward the person's overall rate |
| `jh_starts`, `jh_win_smoothed`, `same_jockey_last` | Horse's career with today's jockey (from the lines), and whether the rider is unchanged |
| `th_starts`, `th_win_smoothed`, `trainer_change`, `first_start_for_trainer` | The same for the trainer |
| `works_last_60d`, `works_since_last_start` | Workout volume |
| `work_rank_pct_avg3`, `work_best_rank_pct5`, `bullet_last3` | Workout rank (rank / group size; 0 = fastest) and bullet works |
| `last_work_furlongs`, `last_work_sec_per_f`, `last_work_handily`, `gate_work_share5` | Last workout's distance, seconds per furlong, handily (not breezing), share from the gate |
| `worked_since_last_start` | Last workout is more recent than the last start |

## V2.4: race-relative (same race, starters only)

For each base value: `_rank_pct` (0 = best, 1 = worst, among runners with a value), `_vs_field` (value minus the mean of the **other** runners with a value) and, where marked, `_vs_best_rival` (advantage over the best other runner; > 0 = better than every rival).

| Prefix | Base value | Better | Best rival |
|---|---|---|---|
| `rr_speed` | `avg_speed_last_3`, else `last_speed` | Higher | Yes |
| `rr_best_speed` | `best_speed_last_5` | Higher | Yes |
| `rr_last_class` | `last_class_rating` | Higher | |
| `rr_class_today` | `class_rating_today_v2` | Higher | Yes |
| `rr_weight` | `actual_weight` | Lower | |
| `rr_form` | `nf_avg3` | Lower | |
| `rr_career_win`, `rr_jockey`, `rr_trainer`, `rr_jockey_90d` | Smoothed win rates | Higher | |
| `rr_ml` | `ml_share` | Higher | Yes |
| `rr_early_pos` | `early_pos_avg5` | Lower | |

Other race-relative features: `ml_share` (morning-line implied chance normalized over starters), `post_rank` (post order among starters), `post_norm` (0 = rail, 1 = widest), `post_rail`, `post_outside_quarter`, `rr_known_speed_share` (share of the field with a speed value), `field_early_speed_others` (other early-speed runners: pace pressure) and `lone_early_speed`.

## V2.5: track and race specialization

| Feature | Definition |
|---|---|
| `post_bias_ae_smoothed`, `post_bias_starts` | Actual/expected wins from earlier dates for the same track, surface, sprint-or-route and post rank (11+ pooled), shrunk toward 1 with 20 pseudo expected wins |
| `track_post_cell_lt_100` | That cell has fewer than 100 earlier starters (a small-sample warning) |
| `is_route` | 8 furlongs or longer |
| `cat_maiden_claiming`, `cat_maiden_special`, `cat_claiming`, `cat_starter`, `cat_allowance`, `cat_stakes`, `cat_other` | Card race type grouped (see the audit for the mapping) |
| `is_graded_stakes`, `female_only_race` | Card grade 1–3; card sex restriction |
| `is_oaklawn` | Track is OP |
| `oaklawn_jockey_win_smoothed`, `oaklawn_trainer_win_smoothed` | The track-specific person rates, at Oaklawn only (NaN elsewhere) |

**Oaklawn safeguards:** there is no separate Oaklawn model, and no feature is fitted on Oaklawn alone. Oaklawn statistics are the general track-specific statistics, shrunk toward each person's overall rate, with sample-size columns next to them.

## Post-time, chart-sourced (`pt_`; `enhanced_with_post_time` only)

| Feature | Definition |
|---|---|
| `pt_surface_known`, `pt_condition_known` | The chart gives the surface used / the track condition |
| `pt_off_turf` | Carded on turf, run on dirt or synthetic (1,069 races) |
| `pt_off_track_today` | Today's condition is off (see `OFF_TRACK`) |
| `pt_wet_record_if_off_track` | `wet_win_smoothed` when today is off |
| `pt_turf_horse_on_dirt` | `surface_win_smoothed` (turf) when the race was taken off the turf |

## Skipped and why

| Proposed feature | Status | Reason |
|---|---|---|
| Pace figures (E1, E2, late) | **Excluded** | `pace_figure_1`, `_2` and `_3` are identical in 100% of 436,388 lines and correlate only 0.18 with speed figures: almost certainly an import defect. Pace comes from the points of call instead |
| Today's track condition / surface as a **pre-race** input | Separate (`pt_`) | Available here only from the post-race chart |
| Sectional times of past races | Not built | Race-level fractions exist, but a runner's own sectional needs lengths at each call combined with the leader's time; left for later |
| Horse weight or vet data | Unavailable | Not in the Equibase files |
| Equipment changes (first-time blinkers) | Not built | The lines store equipment, but its codes were not audited in this batch |
| Within-2023 horse history from the dataset itself | Superseded | The lines give the full career, so the 2023-only reconstruction (which undercounts history before 2023) was dropped |
