# V2.13D shared racing-form features

`shared-printed-racing-form-v1` builds 19 odds-free features and 24 with morning line from Equibase SIMD XML and positioned DRF Paddock PDFs. Both adapters feed the same calculations. The existing Equibase training and inference entry points keep their frozen feature contract. The shared contract is for local academic feature development and requires separate admission before training.

## Feature definitions

| Group | Rule |
|---|---|
| Card and runner | Published nominal distance in furlongs, `log1p` of positive purse, age, sex indicator and listed weight in pounds. Speed ratings, post positions and surfaces are excluded. |
| History and recency | Use only dated, identifiable lines strictly before the card date. Deduplicate matching date/track/race projections and omit conflicting versions. The newest line gives recency. Count visible lines in the last 90 days when at least one older line establishes that the printed list crosses the cutoff. |
| Finish and form | Use DRF's printed finish column and Equibase's printable finish point of call (`F` with print flag `Y`). Scale valid positions as `1 - (position - 1) / (field size - 1)`. Use the latest line, the mean and newest-minus-oldest trend among known scores in the last three lines, and the top-three rate among known positions in the last five. Ambiguous same-day order leaves affected features missing. |
| Near distance | Use comparable published nominal distances within 0.5 furlongs in the last five lines. Compute the count and mean of known finish scores for those lines. Nominal distance can be approximate. Unsupported distance notations leave the distance missing. |
| Workouts | Use distinct dates strictly before the card date. Compute recency and count dates in the last 30 days when an older printed date establishes that the list crosses the cutoff. |
| Race-relative | Use the source's published programs, including entries shown as scratched or also eligible. Compute roster size, form rank among known scores with midranks for ties, listed weight minus the mean of known weights, and the known-form share. |
| Morning line | Add fractional-odds implied probability, a missing indicator, known-odds share, normalized probability share and percentile rank. The last two require odds for every published program. The odds-free configuration is independent of morning-line and historical odds. |

The extractors retain provider, card date, track, race and program keys, source SHA-256 and field scope. DRF file coverage describes the programs visible in the supplied pages. The finish features describe published positions and can differ from official placings after inquiries or disqualifications. No matched cross-provider card was available to measure those source differences.

## PDF coverage

All 30 races and 311 runners produced rows in both configurations. All 311 runners had usable morning lines, so the configurations had identical complete-row counts. Exactly 233 runners had every feature present.

| Feature | Known runners out of 311 |
|---|---:|
| Card distance, log purse, age, sex indicator, weight, printed field size | 311 each |
| Days since latest printed line | 285 |
| Printed lines in the last 90 days | 245 |
| Latest printed finish score | 284 |
| Mean printed finish score in the last three lines | 285 |
| Printed finish trend in the last three lines | 255 |
| Printed top-three rate in the last five lines | 285 |
| Near-distance lines in the last five | 285 |
| Near-distance mean printed finish score in the last five | 261 |
| Days since latest workout | 311 |
| Distinct workout dates in the last 30 days | 310 |
| Printed form percentile | 285 |
| Relative weight, known-form share and all five morning-line features | 311 each |

| Race | Nov 27 complete / total | Nov 28 complete / total | Dec 4 complete / total |
|---:|---:|---:|---:|
| 1 | 7 / 7 | 8 / 8 | 8 / 8 |
| 2 | 8 / 8 | 6 / 9 | 9 / 9 |
| 3 | 3 / 10 | 8 / 8 | 10 / 10 |
| 4 | 10 / 11 | 8 / 12 | 9 / 9 |
| 5 | 11 / 11 | 2 / 12 | 9 / 9 |
| 6 | 3 / 11 | 2 / 7 | 10 / 10 |
| 7 | 0 / 14 | 1 / 14 | 2 / 11 |
| 8 | 10 / 10 | 10 / 10 | 14 / 14 |
| 9 | 8 / 9 | 11 / 11 | 9 / 9 |
| 10 | 13 / 14 | 13 / 14 | 11 / 12 |
| **Total** | **73 / 105** | **69 / 105** | **91 / 101** |

## Verification

The January–October 2023 replay covered **3,855 XML cards, 30,301 races and 251,746 published programs**. The archived XML matched all 244,039 development rows on program, distance, log purse, age, sex indicator, weight and morning-line implied probability. The shared field includes 7,707 additional programs shown on the cards that the prior active-field cohort excluded. Across the shared roster, 144,050 rows had all 19 odds-free features and 143,205 had all 24 morning-line features. The two configurations returned identical common columns on all three PDFs and one archived XML card per development month.

The entry points are `extract_xml(data, filename, config)` and `extract_pdf(data, config)` in `tools/shared_racing_form_v1.py`. Both default to `odds_free` and accept `with_morning_line`.

Run `tools/v213d_shared_form_coverage.py` with the pinned V2.12C development dataset via `--dataset`, the protected Equibase database via `--source-db`, the existing 2023 PP archive via `--pp-archive`, and local PDF paths. Use `--workers` to parallelize XML replay. The CLI verifies the development and authorization hashes, reads January–October card receipts from the database in immutable mode, and checks each archived XML snapshot against its receipt. It emits only aggregate coverage, with all feature counts by PDF race. The run is saved locally under `%LOCALAPPDATA%/OaklawnTabNet/v2_development/evidence/v213d_shared_form_coverage.json`.

The targeted suite passed 43 tests, including cross-source parity on a synthetic pair, odds-free invariance, missing values, dates, ties and outcome-field refusal. Protected V1 files, source databases, V2.9 artifacts and test lock, V2.12D artifacts and pinned code, and the academic authorization record matched before and after. No fitting or scoring ran.
