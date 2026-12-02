# Model-ready dataset

> **Later work:** this report describes the Hong Kong baseline, and its results stand as written. Its statements that Equibase was not used describe that time. The project owner later confirmed Equibase's academic-research provision, and Equibase was then trained on in a [separate experiment](MULTISOURCE_TRAINING_REPORT.md).

- **Result:** a dataset built from the **CC0 Hong Kong racing data**. The Equibase 2023 dataset is not used because its rights are unconfirmed (§2).
- **Dataset:** `%LOCALAPPDATA%\OaklawnTabNet\academic_mvp\datasets\hk_cc0_academic_dataset_v1_e35645bf54e8\`, outside the project and outside OneDrive.

Building the dataset does not train or activate a model, and it does not change any source data.

## 1. What was reused
| Component | Status | Reused how |
|---|---|---|
| `models/model_lab.py` | **Works:** a logistic-regression baseline and TabNet (`pytorch-tabnet` 4.1.0 installed), whole-date split, per-race evaluation (top-pick accuracy, race log loss, Brier vs uniform), inactive candidates, explicit activation | the dataset uses its `MODEL_FEATURES` column names and race grouping (`race_date`, `track`, `race_number`), so `evaluate()` and `shares_from_scores()` can score it |
| `models/history_features.py` (`build_training_frame`) | **Works and is leakage-tested,** but keys horse history only on Equibase-provenance registration IDs (`identity_source` ∈ PP_* / VERIFIED_MAPPING) | not called: Hong Kong horse IDs carry no such provenance, and widening it would change a protected original. The new builder applies **the same rules** (earlier dates only, day accumulators updated after the whole date, unknown identity means NaN history) |
| `models/training_gate.py` | **Works:** a fail-closed 10-check gate, Equibase/Oaklawn-oriented (licence check 10 UNRESOLVED) | unchanged; the academic experiment runs separately from it |
| `tools/oaklawn_training_features_v1.py` | **Works** on the ATR archive (597 entries; ATR is personal-use only) | not used: too small, and the rights do not fit |

## 2. Data rights decision
| Source | Rights | Used? |
|---|---|---|
| **Hong Kong racing** (`data/external_free/hong_kong_racing_cc0.sqlite3`, Kaggle "hkracing") | **CC0-1.0** as published by the owner; SHA-256 of both source files recorded in its `provenance` table | **Yes**: the builder checks that every provenance row states CC0 |
| Equibase 2023 | Derived datasets and machine-learning training are **unconfirmed in writing** | **No:** `--source equibase_2023` is refused in code (test) |
| At The Races archive | personal private use only | No |
| `data/external_free/nyra_2019` | empty folder, no licence evidence | No |
| Synthetic | | used for the rule tests |

## 3. The dataset
| File | Contents | SHA-256 |
|---|---|---|
| `features.csv` | 79,295 rows: 10 identifier/split columns + 26 features | `8a3da408eb58c202…` |
| `labels.csv` | the same 79,295 `entry_id`s, in the same order: labels and evaluation references | `3da8a214b7b0fcc9…` |
| `excluded.csv` | 12 excluded races with the reason | `8123f78476bb79c1…` |
| `manifest.json` | source SHA-256 and licence, definitions, counts, splits, coverage, file hashes | `57d1579c8babec1a…` |

**Counts (measured):**

| Measure | Value |
|---|---|
| Source | 79,447 runs in 6,348 races (one race in the source has no runs) |
| Rows (valid starters) | **79,295** |
| Training-ready races | **6,336** |
| Racing dates | 682 |
| Distinct horses / jockeys / trainers (source IDs) | 4,405 / 186 / 176 |
| Excluded | 12 races (152 runs), all `DEAD_HEAT_OR_NO_WINNER`; 0 scratches, since the source holds finishers only |
| Field size | 4–14 (mostly 12–14) |

**Identifiers** (in `features.csv`):

| Column | Meaning |
|---|---|
| `entry_id` | `HK:<race_id>:<horse_no>` |
| `race_id` | **the race grouping key** |
| `race_date`, `track` (ST / HV), `race_number` | race identity |
| `program_number` | the runner's number in the race |
| `horse_key`, `jockey_key`, `trainer_key` | `HK_CC0:H:<id>` etc.: **source IDs, never names** (the source has no names at all) |
| `split` | train / validation / test |

**Features**, each known before the race or computed from earlier dates only:

| Feature | Definition | Non-missing |
|---|---|---|
| `post_position` | starting stall (draw) | 100% |
| `distance_furlongs` | metres / 201.168 | 100% |
| `days_since_last` | days since the previous start in the data | 94.4% |
| `past_starts`, `past_wins` | earlier-date starts / wins in the data window | 100% |
| `career_win_pct` | past_wins / past_starts (NaN on debut in the data) | 94.4% |
| `last_finish`, `avg_finish_last_3` | the previous finish; the mean of the last 3 | 94.4% |
| `surface_starts`, `surface_win_pct` | the same, on today's surface | 100% / 91.7% |
| `jockey_starts`, `jockey_win_pct` | by jockey ID, earlier dates | 100% / 99.2% |
| `trainer_starts`, `trainer_win_pct` | by trainer ID, earlier dates | 100% / 99.6% |
| `is_dirt`, `is_turf`, `is_synthetic` | surface one-hot (Hong Kong: turf or all-weather) | 100% |
| `history_known` | 1 if the horse has a stable source ID (all rows here) | 100% |
| `horse_age`, `horse_rating` | card age; official rating before the race | 100% |
| `declared_weight`, `actual_weight` | declared body weight; weight carried (lb) | 100% |
| `race_class`, `race_prize` | race class code; advertised prize | 100% / 92.6% |
| `field_size` | runners that went to post | 100% |
| `venue_happy_valley` | 1 at Happy Valley, 0 at Sha Tin | 100% |

- The first 17 features have the names and meanings of `history_features.MODEL_FEATURES`.
- The 4,405 rows with no earlier start (5.6%) are each horse's first appearance. Their history is NaN or 0 by definition, never imputed in the file.

**Labels** (in `labels.csv`, separate from the features):

| Column | Meaning |
|---|---|
| `finish_position` | official finishing position |
| `won` | 1 if `finish_position` = 1; exactly one winner per race |
| `lengths_behind` | post-race margin; **evaluation only**. The source uses 999 as a sentinel |
| `market_final_odds` | final win odds, known only at the off; **evaluation reference only** (a market baseline), never a feature |

## 4. Chronological split (whole dates; 70 / 15 / 15 % of dates)
| Split | Dates | Racing dates | Races | Rows |
|---|---|---|---|---|
| train | 1997-06-02 → 2003-02-05 | 477 | 4,415 | 55,201 |
| validation | 2003-02-09 → 2004-06-17 | 103 | 963 | 12,077 |
| test | 2004-06-20 → 2005-08-28 | 102 | 958 | 12,017 |

No race and no date is in two splits (tested). The source obscures the real calendar dates but keeps their order; the dates above are as stored.

## 5. Leakage prevention: evidence
- **Point in time:** each date is featured in full, and only then are its results added to the horse, jockey and trainer accumulators. Tests:
  - A jockey's earlier race on the same day is **not** counted.
  - A week later both rides count.
  - Changing the target race's own result does not change its features.
  - Adding future races does not change any earlier row.
- **On the real data:** for 300 randomly sampled rows, `past_starts` equals the number of that horse's rows on strictly earlier dates.
- **No outcomes in features:** finish, winner, margins, sectional and final times, and odds are absent from `features.csv` (test). Labels are in a separate file.
- **Identity:** source IDs only. Two different horses with the same name never share history (test). A missing ID gives NaN history and `history_known = 0`, never zero starts (test).
- **Splits:** whole dates, chronological (test).
- **Exclusions:** dead-heat wins, duplicate entries, fewer than 2 starters and no-finish (scratch) runners are excluded and listed (tests on synthetic data, since the real source has none of the last three).

## 6. Tests
- **`tests/test_academic_dataset_v1.py`: 13 run, OK.** It covers:
  - leakage: 3 tests
  - splits and grouping: 2
  - scratches and missing IDs: 2
  - names: 2
  - isolation: 2 (it refuses the project, OneDrive and guarded paths, and Equibase)
  - determinism and never-overwrite: 1
  - real-data counts and the unchanged source hash: 2
- **Determinism on the real data:** a second full build produced the identical content hash and was refused, because that dataset folder already exists.

## 7. Reproduce
```powershell
$py = "$env:LOCALAPPDATA\OaklawnTabNet\venv\Scripts\python.exe"
& $py tools\academic_dataset_v1.py --check     # build in memory, print counts and splits, write nothing
& $py tools\academic_dataset_v1.py             # write a new folder under %LOCALAPPDATA%\OaklawnTabNet\academic_mvp\datasets\
& $py -m unittest tests.test_academic_dataset_v1
```
- Add `--hk-db <file>` to both commands to use a source database rebuilt with `tools/hk_cc0_import_v1.py` (see the README).
- The output folder name comes from the content hashes, so the same source and code always give the same name. An existing folder is never overwritten; delete or move the old one yourself to rebuild.
- `--out` chooses another parent folder. The project, OneDrive and protected paths are refused.

## 8. Known limitations
- **Not Oaklawn and not North American racing.** These are Hong Kong 1997–2005 races. Results show the method works, not Oaklawn accuracy.
- **Obscured dates:** the order is real, but the gaps may not be, so `days_since_last` is approximate.
- **History window:** the history covers only races in the dataset, so early rows have short histories (burn-in).
- **Field size:** `field_size` counts runners that went to post, which is known at post time. A prediction made earlier would need declared runners.
- **Going** (track condition) is not used yet. Odds are kept only as an evaluation baseline.
- **Equibase** stays out until its use is confirmed in writing, and the builder refuses that source.
- **Privacy:** the dataset is derived from public CC0 data, but it stays local by default, like all data outputs.
