# V2.12B Equibase racing-form features

The `equibase-pp-card-v1` contract builds 37 odds-free features. The separate `with_morning_line` configuration adds five columns. Both use only the original Equibase SIMD past-performance XML. The same extractor handles a new XML card and the archived snapshot of a 2023 development card.

## Feature list

| Group | Columns |
|---|---|
| Race and runner | `distance_furlongs`, `log_purse`, `horse_age`, `is_female`, `actual_weight`, `surface_dirt`, `surface_turf`, `surface_synthetic`, `field_size`, `post_position`, `post_rank_pct` |
| Recent form | `days_since_last`, `days_since_last_missing`, `printed_starts_last90`, `last_finish_score`, `mean_finish_score_last3`, `finish_score_trend_last3`, `top3_rate_last5` |
| Speed | `last_speed`, `mean_speed_last3`, `best_speed_last5`, `speed_std_last5`, `speed_trend_last3`, `last_speed_missing` |
| Surface and distance history | `same_surface_starts_last5`, `same_surface_mean_finish_last5`, `near_distance_starts_last5`, `near_distance_mean_finish_last5` |
| Workouts | `days_since_last_workout`, `workout_days_last30`, `workout_missing` |
| Field comparisons | `speed_rank_pct`, `speed_vs_field_mean`, `form_rank_pct`, `weight_vs_field_mean`, `field_speed_known_share`, `field_form_known_share` |
| Morning-line configuration only | `morning_line_implied`, `morning_line_missing`, `morning_line_share`, `morning_line_rank_pct`, `field_morning_line_known_share` |

## Eligibility and definitions

- A supported card declares itself complete and supplies the stated number of distinct races. A supported Thoroughbred race supplies its declared count of printed entries, distinct program numbers, known entry status and at least two active entries. Blank and `N` are active. Scratched (`S`), also-eligible (`A`) and main-track-only (`M`) entries are retained in exclusion metadata. Counts using a different convention require validation before support.
- Current distance accepts Equibase furlong and yard units. Unknown surfaces yield missing indicators. Post percentile places the innermost active post at 0 and the outermost at 1. It is missing for every runner when the active posts are missing or duplicated.
- Historical inputs come from identifiable, official printed lines strictly before the race date. Identical projected records count once and conflicting duplicates are omitted. History is missing when the registration ID is absent or shared across entry sections on the card. A missing history does not imply a debut.
- A finish score is `1 - (finish - 1) / (historical field size - 1)`. Averages and trends use valid values within the most recent three or five printed starts, as named. Trends subtract the oldest usable value from the newest usable value in the window. Speed consistency is the population standard deviation and requires three usable figures. Near distance means within 0.5 furlongs. Workout counts use distinct printed dates within 30 days and do not reuse historical aggregate values.
- Missing feature values are explicit nulls. Speed and form percentiles use known peers, with 1 for best, midpoint ties, and at least two known values. Field means include the runner. Morning-line share and rank require usable odds for the entire active field.
- Direct target-race outcome fields cause refusal. Same-day and later historical records are excluded. Replay checks the dataset and source database digests, the recorded pre-race availability date and the archived XML receipt. The frozen dataset supplies eligible race keys only. Replay retains the full printed field without joining results or reading November–December XML.

## Entry points

- `tools/racing_form_features_v1.py` provides `extract_xml(data, filename, config)`. It returns the accepted races, ordered feature dictionaries, excluded entries and refusal reasons.
- `tools/v2_form_development.py` provides `replay_development(dataset, source_db, pp_archive, config)`. The CLI prints aggregate coverage and accepts `--cards-per-month` for evenly spaced development samples. The archive is read in place. Keep all licensed runner-level features local.

PDF and OCR scoring remain blocked. The extractor produces inputs only. Studio prediction, model training and selection of a label policy for printed runners that did not start remain separate from this work.

## Development coverage

The frozen development inventory contains 30,984 eligible races across 3,865 cards. The audit replayed a 100-card sample spaced across January–October 2023. It accepted 804 of 825 eligible races (97.5%), with 6,607 active runners and 248 explicitly excluded entries. All 21 refusals had mismatched declared and printed field counts.

| Input | Present among 6,607 active runners |
|---|---:|
| Distance, purse, age, sex, surface, post and post percentile | 6,607 each |
| Weight | 6,601 |
| Printed start recency and recent finish-score average | 6,171 each |
| Latest speed and three-start speed average | 5,924 and 6,095 |
| Five-start speed consistency | 5,254 |
| Same-surface and near-distance mean finish scores | 5,643 and 5,398 |
| Workout recency from the card | 5,815 |
| Morning line and complete-field morning-line share | 6,593 and 6,554 |

The sample establishes availability for the supported source, with no claim about model performance. Full-archive coverage and outcome-label policy remain open. The targeted suite passed 41 tests, including exact archive/live parity, field refusals, missing and tied values, and target, same-day and future outcome leakage checks.
