# V2.0 data audit

Audit of the data behind the V1 Equibase model, done before any V2 feature work. Figures are aggregates only: no runner-level Equibase data appears here. Distributions and correlations use the **training split only** (January–August 2023). Validation and test rows count only towards missing-value totals, and labels were not read for the audit.

Tools: `tools/v2_data_audit.py` (49-feature audit) and `tools/v2_feature_builder.py` (prerequisite gate and V1 reproduction). Evidence is kept outside the repository in `%LOCALAPPDATA%\OaklawnTabNet\v2_development\evidence\`.

## 1. Inventory

| Artifact | Location | State |
|---|---|---|
| Equibase 2023 SQLite (3.6 GB) | OneDrive project `data/equibase_2023.sqlite3` | Restored 2026-12-01. **SHA-256 matches V1's record** (`5eb96b31…0f76`). Opened read-only (`mode=ro&immutable=1`, `query_only`) |
| Hong Kong CC0 SQLite | OneDrive project `data/external_free/hong_kong_racing_cc0.sqlite3` | Restored; **SHA-256 matches** (`4a6a85b8…aa6cb`). Not used by V2 |
| Frozen V1 dataset `multisource_academic_dataset_v1_77b13f9bd637` | `%LOCALAPPDATA%\…\academic_multisource_experiments\datasets` | Every file matches its manifest. **Authoritative list of eligible races, runners and card dates** |
| V1 experiment `multisource_20261031T064111Z_433582` (9 models + full-history refit) | `…\experiments` | Unchanged (hashed before and after V2) |
| Hong Kong dataset and experiment | `%LOCALAPPDATA%\…\academic_mvp` | Unchanged |
| `label_tiers.csv`, `pp_card_file_timestamps.csv` | Formerly `automation/equibase_final_design_review/` | **Lost.** Not on this machine after the restore, nor in the downloaded OneDrive archive. **Not reconstructed** |
| Downloaded `OneDrive_2_12-1-2026.zip` | Downloads | Partial Oaklawn 2024–2026 material (At The Races review files, winners-only rows, meet summaries). **Not used**: unverified, partial, or licence-restricted |

### Reproducibility limitation: the two missing CSVs
V1 used the label-tier file (dead heats, races needing review) and the card-timestamp file (proof that each card was written before race day) to decide eligibility. Their **results** survive in the frozen dataset: `card_known_as_of` on every row, and `exclusions.csv` with each excluded race's reason. V2 therefore uses the frozen dataset as the eligibility authority. **V1's race list cannot be rebuilt from scratch**, and any change to the eligibility rules would need those files recreated from the original card ZIPs and charts. The scripts that produced them are not in the repository either.

### Prerequisite gate (the frozen dataset is enough to keep V1's leakage rules)
Checked by `check_prerequisites` on every build:

| Check | Result |
|---|---|
| Rows / races | 264,399 / 35,741 |
| `card_known_as_of` missing | 0 |
| `card_known_as_of` on or after race day | 0 |
| Card date varying within a race | 0 |
| `entry_id` consistent with `race_id`; labels aligned | Yes |
| Review-tier races recorded (needed to rebuild V1's jockey and trainer statistics) | 13, in `exclusions.csv` |

**V1 reproduction:** history and workouts for all 264,371 verified rows were recomputed from the raw database with V1's own functions and the frozen card dates:
- `recent_lines_known`, `days_since_last`, `last_finish`, `avg_finish_last_3`, the three speed features, `last_class_rating`, `last_finish_fraction`, the distance and track records, `works_last_30d` and `days_since_last_work` all match on **every row (0 mismatches)**.
- `last_work_rank_pct` differs on 21 rows (0.008%). V1's query left the order of same-date workouts to SQLite; V2 now orders them deterministically.
- Jockey and trainer starts rebuilt from the charts match V1's `jockey_starts` and `trainer_starts` on **every row**.

A date alone is not the evidence here. The evidence is the per-row card date, combined with each line's and workout's own `first_seen_as_of`.

## 2. Raw database fields

| Table | Rows | Fields |
|---|---|---|
| `pp_races` (cards) | 53,279 | race_key, card_key, race_date, race_number, breed, course_type, surface, distance_id/unit, distance_published, race_type, age_restriction, sex_restriction, conditions, purse_usd, max_claim_price, grade, race_name, number_of_runners, post_time_raw |
| `pp_starters` (card runners) | 472,633 | registration_id, program_number, horse_name, foaling_year/area, sex, color, sire, dam, post_position, weight, equipment, medication, scratch_indicator, claim_price, morning_line_odds, apprentice_allowance, todays_class_rating, jockey_id/name, trainer_id/name, owner, summaries_json |
| `pp_lines` (past performances, first-seen version) | 684,564 | pp_track, pp_date, pp_race_number, first_seen_as_of, official_indicator, race_type, course_type, surface, distance_id/unit, track_condition, number_of_starters, purse_usd, max_claim_price, weight, odds_raw, favorite, post_position, program_number, official_finish, class_rating, pace_figure_1–3, speed_figure, dead_heat, dq, claimed, jockey_id, trainer_id, equipment, medication, short_comment, detail_json (company, fractions, long_comment, points_of_call), content_sha256, sightings, conflicts |
| `pp_line_versions` | 102,713 | Later versions of a line (V1 and V2 use the first-seen version) |
| `pp_workouts` | 398,137 | work_track, work_date, first_seen_as_of, distance_id, timing_raw, course_type, track_condition, gate, workout_type, ranking, ranking_group |
| `results_races` / `equibase_race_details` (charts) | 35,986 | Surface used, track condition, weather, fractions, win time, pace JSON, footnotes: **post-race** |
| `results_entries` | 301,913 | Starters and non-runners, finish, odds, jockey and trainer keys: **labels and later-date statistics only** |
| `horses`, `horse_entry_links` | 46,293 / 301,913 | Identity |
| `pp_cards`, `equibase_archives`, `results_sources`, `tracks` | | Provenance |

**Value scales found:** speed figures, `todays_class_rating` and pace figures are stored in tenths; `odds_raw` in hundredths (760 = 7.60-1); lengths in hundredths; workout times in hundredths of a second; distances in hundredths of a furlong (yards for unit `Y`). Every eligible race is a thoroughbred race (`breed = TB`).

### Integrity problems in the raw data
| Problem | Size | Handling |
|---|---|---|
| `pace_figure_1`, `_2` and `_3` are identical in **100%** of the 436,388 lines that have them, and correlate only 0.18 with speed figures | Every line | **Excluded.** Probably an importer defect (one XML tag read three times). Pace and running style come from `points_of_call`, which 100% of lines have |
| Turf races run on another surface: card says turf, chart says dirt (900) or synthetic (169) | 1,069 races | V1 calls them turf. V2 adds `pt_off_turf` in a separate post-time configuration (§5) |
| Card course `M` (hurdle, 113) and `B` (timber, 42) | 155 races | Jump races. V2 adds `is_jump_race`; it explains every weight over 140 lb |

## 3. The 49 original features

Missing shares are over all 264,399 Equibase rows; the zero share is shown where zero is meaningful. History status: 250,118 rows with past-performance lines, 14,253 debut runners, 28 unverified, **0** with starts but no lines.

| Feature | Missing | Finding |
|---|---|---|
| post_position | 0.01% | 0.83% of rows have a post above `field_size` (posts keep scratched numbers). V2 adds `post_rank` among starters |
| distance_furlongs | 0 | 1f–32f. Short races (1–3.5f) are genuine; 16f+ races are jump races |
| field_size | 0 | **A card count, not starters.** It differs from actual starters in many races (median 0, up to 10 fewer starters; 192 rows have more starters than it). V2 adds `field_starters` |
| horse_age, actual_weight, sex flags, equipment, lasix | 0.01% (unverified rows) | Weights 103–170 lb; all over 140 lb are jump races |
| days_since_last, last_finish, avg_finish_last_3, last_finish_fraction, career_win_pct | 5.40% | **Missing = debut runner** in every case. The median imputation in V1 gives a debut runner a typical last finish. V2 adds history-status indicators |
| past_starts, past_wins, surface_starts, recent_lines_known | 0.01% | Zero is genuine (debut runner) |
| surface_win_pct | 9.98% | Missing when the horse has never run on today's surface (4.8% of horses with lines). V2 shrinks it toward the career rate |
| distance_win_pct, track_win_pct | 9.69%, 22.67% | The same pattern. V2 adds smoothed versions |
| jockey_starts / win_pct, trainer_starts / win_pct | 0.41–2.13% | NaN = unknown ID; 0 starts = no earlier ride. **Left-censored:** 52% of January rows have fewer than 20 earlier jockey starts, against 1% in December. V2 adds shrinkage |
| is_dirt / is_turf / is_synthetic | 0 | One-hot in every row. "Unknown" cannot occur in 2023 (the card always gives D or T); see the off-turf problem in §2 |
| morning_line_implied, ml_known | 0.19% | The race total ranges well outside 1 (scratched horses removed). V2 adds `ml_share`, normalized over starters |
| class_rating_today | 9.31% | **Scale:** stored in tenths on the speed-figure scale. Its median is 633, ÷10 lies within −2.7…+1.6 of `avg_speed_last_3` (IQR) and r = 0.96. It is not the same measure as `last_class_rating` (41–124, r = 0.82). Missing for all debut runners and 4.1% of others. V2 adds `class_rating_today_v2 = /10` and keeps the two class measures separate |
| apprentice_allowance | 0.01% | 91% zero; genuine |
| log_purse | 0 | |
| log_claim_price | 43.1% | Missing for non-claiming races. 4.6% of rows carry a claim price in a non-claiming race (optional claimers); 0.9% of claiming rows have none. V2 adds `claiming_price_missing` |
| is_claiming / is_maiden / is_stakes / is_allowance | 0 | **3.07% of rows fit none of the four** (starter allowances, trials). 808 rows are both claiming and allowance (optional claiming). V2 replaces them with seven exclusive categories from the card's race-type code |
| first_time_starter | 0.01% | |
| last_speed, avg_speed_last_3, best_speed_last_5 | 9.31%, 6.17%, 6.17% | Debut runners, plus 4.1% / 0.8% of horses with lines that lack figures. V2 adds `speed_missing` |
| last_class_rating | 5.86% | |
| works_last_30d | 0.01% | **Zero is ambiguous:** 15,840 rows are 0 because no workout is recorded at all, against 85,305 that had works but none in 30 days. V2 adds `work_record_missing` |
| days_since_last_work, last_work_rank_pct | 6.00% | No workout recorded |

**Consistency rules with zero violations:** wins > starts, surface starts > starts, negative day gaps, debut runners with lines, lines without starts, female and intact-male together, best speed below average speed, any row whose person statistics or card date is on or after race day.

**Redundancy (train split, |r| ≥ 0.90):** class_rating_today–avg_speed_last_3 0.965; class_rating_today–best_speed_last_5 0.920; avg_speed_last_3–best_speed_last_5 0.911.

**Leakage risks reviewed:**
- None of the 49 features reads the target race. The forbidden-column check passes.
- `field_size` is a card count and is safe.
- Two V1 behaviours are safe but should be understood. Jockey and trainer statistics count every non-review chart race, including races that are themselves excluded (dead heats, unproven card times). The scoring set is the actual starters, known at post time.
- The two missing CSVs are not a leakage risk for V2, because the per-row card dates they produced are in the frozen dataset.

## 4. Feature availability (proposed in the V2 brief)

| Proposed feature | Status | Source / reason |
|---|---|---|
| Recent form, normalized finishes, consistency | **Derivable** | Past lines (full career) |
| Speed progression | **Derivable** | Past-line speed figures |
| Class progression | **Derivable** | Purse, claim price, race type and class rating of past lines |
| Rest and racing frequency | **Derivable** | Past-line dates |
| Distance and surface performance | **Derivable** | Card summaries + past lines |
| Pace and running style | **Derivable (points of call)** / pace figures **unavailable** | Pace figures are defective (§2) |
| Jockey and trainer 30/60/90-day, track-specific | **Derivable** | Charts of earlier dates |
| Jockey–horse, trainer–horse combinations | **Derivable** | Past-line jockey and trainer IDs (full career) |
| Workouts | **Derivable** | Distance, time, gate, type, rank |
| Small-sample smoothing | **Implemented** | A priori constants |
| Race-relative speed, class, weight, form, connections, post | **Derivable** | Same-race starters |
| Track-specific statistics, post-position bias | **Derivable** | Charts / eligible races of earlier dates |
| Race categories | **Derivable** | Card race-type code (7 groups) |
| Track condition | **Partial** | Past conditions are pre-race. **Today's** condition exists only on the post-race chart, so it sits in the separate `pt_` configuration |
| Oaklawn-specific statistics | **Partial** | 645 Oaklawn races in 2023, none in validation. Implemented through shrunk track-specific statistics only |
| Sectional times of past races | **Partial, not built** | Race fractions plus lengths at each call; deferred |
| Weather | **Unavailable pre-race** | Chart only; not used |

## 5. Existing model performance (recorded, not rerun)
From the frozen experiment's saved files.

| Model | Validation top pick | Validation log loss | Test top pick | Test log loss |
|---|---|---|---|---|
| Logistic regression, 49 features (chosen) | 33.7% | 1.736 | 31.7% | 1.785 |
| TabNet, 49 features | 32.6% | 1.749 | 31.6% | 1.794 |
| Morning-line favourite | 32.6% | 1.767 | 31.7% | 1.812 |
| Uniform | 15.0% | 1.977 | 13.7% | 2.043 |

**Test-split policy for V2:** the November–December 2023 test split has already been scored once. V2 must be compared on **validation** (September–October 2023) or with rolling-origin checks inside January–October. Any further look at the test split needs explicit owner approval and counts as a second look.
