# Multi-source training and evaluation

This report covers the second round of modelling: a winner-prediction model trained on Equibase's 2023 North American races, compared with a model that adds the Hong Kong races and with the earlier Hong Kong model. All figures come from one frozen run, `multisource_20261031T064111Z_433582`.

**The short version:** the best model was a logistic regression on Equibase data. On 4,757 unseen races it picked 31.7% of winners. A random guess would get 13.4%. The morning-line favourite, which the track prints before the race, also got 31.7%, so the model did not pick more winners than that simple baseline. Its probabilities were slightly more accurate than the morning line's. TabNet did not beat logistic regression, and adding Hong Kong races did not help.

## Data
| Source | Permission | Races used | Runners used | Dates | Use |
|---|---|---|---|---|---|
| Equibase 2023 charts and past-performance cards | The project owner confirms Equibase provided it for academic research. See "Rights" below | 35,741 | 264,399 | 2023-01-01 to 2023-12-31 | Trained and tested |
| Hong Kong racing (Kaggle *hkracing*) | CC0 1.0 | 6,336 | 79,295 | 1997 to 2005, source dates obscured | Combined model and baseline |
| **Total** | | **42,077** | **343,694** | | |

Equibase covers 118 tracks, all thoroughbred. Oaklawn Park accounts for 645 of the races and 5,693 of the runners.

**Left out, and why:**

| Source | Size | Reason |
|---|---|---|
| At The Races archive | 60 races, 597 results | No race is verified against an official chart, the site's terms allow only personal use, and there are no registration IDs |
| Oaklawn 2026 pilot and overnights | 55 races, 545 entries | Too small, and the results come from the unverified At The Races pages |
| `race_history` results | 16 rows, 2 races | Too small, and not a training set |
| Wikipedia stakes data | Display only | No dates, name-based matching only, and a share-alike licence |

### Equibase exclusions
The charts hold 35,986 races and 266,304 starters. Another 35,609 entries were scratched or did not run, and they are not rows in the dataset.

| Reason | Races | Starters |
|---|---|---|
| Card file not provably written before race day | 170 | 1,316 |
| Dead heat for the win | 62 | 477 |
| Chart needs manual review | 13 | 112 |
| **Eligible** | **35,741** | **264,399** |

Races with a disqualification stay in, using the official order. 28 starters have no verified identity: they stay in the race with unknown horse history (99.99% of rows are verified).

### Splits
Each source is split by whole dates, in date order.

| Source | Split | Dates | Races | Runners |
|---|---|---|---|---|
| Equibase | Train | 2023-01-01 to 2023-08-31 | 24,428 | 177,664 |
| Equibase | Validation | 2023-09-01 to 2023-10-31 | 6,556 | 48,940 |
| Equibase | Test | 2023-11-01 to 2023-12-31 | 4,757 | 37,795 |
| Hong Kong | Train | 1997-06-02 to 2003-02-05 | 4,415 | 55,201 |
| Hong Kong | Validation | 2003-02-09 to 2004-06-17 | 963 | 12,077 |
| Hong Kong | Test | 2004-06-20 to 2005-08-28 | 958 | 12,017 |

Oaklawn has 565 training races (4,912 runners), none in validation because it did not race in September or October, and 80 test races (781 runners) from 2023-12-08 to 2023-12-31.

## Features
The Equibase model has 49 pre-race features. The shared model uses 21 that both sources have, plus a source flag.

- **Race card:** post position, distance, surface, field size as carded, age, weight, sex, morning line, purse, claim price, race type, class rating, equipment and medication.
- **Lifetime record printed on the card:** starts, wins and record on today's surface.
- **Past-performance lines:** days off, recent finishes, speed figures, class rating, and record at this track and at similar distances.
- **Published workouts:** count in the last 30 days, days since the last one, and its rank.
- **People:** jockey and trainer records from earlier dates, by ID.

**Not used:** the target race's finish, final odds, payoffs, margins, times and comments.

**How future information is kept out:**
- A race counts only if its card file's last-written date is before race day. That file date is evidence rather than proof, because it depends on the writer's clock.
- A past race or workout counts only if it happened before the card file was written and was seen by race day.
- Jockey and trainer records use earlier dates only, so results from earlier races on the same day never count.
- Post position and weight come from the card, because charts renumber posts after scratches.
- A test confirms that changing a race's result leaves that race's features unchanged.

**Identity:** horses are linked only by registration ID when the chart and card agree, and never by name. Foreign horses with two IDs stay separate. Placeholder jockey or trainer IDs, and IDs carrying two surnames (8 jockeys, 12 trainers), are treated as unknown.

## Method
1. Imputers and scalers were fitted on training races only.
2. Three groups of candidates were fitted: Equibase with all features, Equibase with shared features, and Equibase plus Hong Kong with shared features. Each group had a logistic regression (C of 0.01, 0.1 or 1.0) and TabNet. The Equibase all-features TabNet tried two architectures; the others tried one.
3. Each runner's score became a race probability, either as a share of the race total or through a softmax with a temperature chosen on validation.
4. The final choice was the lowest **Equibase validation race log loss**: logistic regression, all features, C = 1.0, share scoring.
5. That choice and every model file's SHA-256 were frozen before test labels were loaded. The test split was then scored once.

**Scoring set:** only horses that actually started share the race's probabilities, so these results describe a prediction made at post time, after scratches are known.

## Results
**Equibase test split: 4,757 races, 37,795 runners.** Brackets are 95% bootstrap intervals over races. Lower log loss and Brier scores are better.

| Model | Winners picked | Top-pick accuracy | Race log loss | Brier |
|---|---|---|---|---|
| **Logistic regression, all features (chosen)** | **1,506** | **31.7%** [30.4, 33.0] | **1.785** [1.767, 1.803] | **0.792** |
| TabNet, all features | 1,505 | 31.6% [30.4, 32.9] | 1.794 [1.775, 1.814] | 0.795 |
| TabNet, Equibase + Hong Kong, shared features | 1,158 | 24.3% [23.2, 25.7] | 1.925 [1.911, 1.938] | 0.835 |
| Logistic regression, Equibase, shared features | 1,155 | 24.3% [23.0, 25.5] | 1.925 [1.910, 1.941] | 0.836 |
| Logistic regression, Equibase + Hong Kong, shared features | 1,134 | 23.8% [22.6, 25.0] | 1.927 [1.912, 1.941] | 0.835 |
| TabNet, Equibase, shared features | 1,138 | 23.9% [22.7, 25.1] | 1.930 [1.915, 1.944] | 0.836 |
| Morning-line favourite (baseline) | 1,509 | 31.7% [30.4, 32.9] | 1.812 [1.796, 1.828] | 0.801 |
| Random guess | | 13.4% expected | 2.043 [2.036, 2.050] | 0.866 |

**What these results mean:**
- **Against chance:** the model picks winners about 2.4 times as often as a random guess.
- **Against the morning line:** the top-pick rate is tied, 1,506 winners to 1,509. The model's log loss is 0.027 lower (95% CI 0.021 to 0.032), so its probabilities are slightly better. The morning line is one of its inputs and its largest weight.
- **TabNet against logistic regression:** on all features, TabNet's log loss is 0.009 worse (95% CI 0.004 to 0.015) with a tied top-pick rate. On shared features neither is clearly better. TabNet was given a small search, so a larger one might change this.
- **Adding Hong Kong races:** no measurable benefit. For logistic regression, the combined model minus the Equibase model on the same features is +0.002 in log loss (95% CI −0.004 to +0.008).
- **Extra Equibase features:** moving from shared features to all features raised the top-pick rate from about 24% to about 32%. This experiment did not measure how much of that gain comes from the morning line alone.
- **Calibration:** good in the middle and slightly high at the bottom. The lowest tenth predicted 3.4% and won 1.7%; the highest tenth predicted 34.1% and won 35.8%.

### Oaklawn Park
24 winners in 80 test races, December 2023.

| Model | Winners picked | Top-pick accuracy | Race log loss |
|---|---|---|---|
| Logistic regression, all features (chosen) | 24 | 30.0% [20.0, 40.0] | 2.003 [1.843, 2.172] |
| TabNet, all features | 27 | 33.8% [22.5, 45.0] | 2.018 [1.824, 2.227] |
| Morning-line favourite | 26 | 32.5% [22.5, 42.5] | 2.010 [1.850, 2.182] |
| Random guess | | 10.8% expected | 2.256 |

The intervals are too wide to separate these models, so this is not a firm verdict on Oaklawn. A real answer needs about 1,000 later Oaklawn races that the model has not seen.

### Other tracks
The chosen model's results for the largest test tracks:

| Track | Races | Top-pick accuracy | Morning line | Log loss |
|---|---|---|---|---|
| GP | 307 | 31.6% | 33.6% | 1.775 |
| DED | 299 | 32.8% | 32.8% | 1.809 |
| AQU | 273 | 27.8% | 26.4% | 1.848 |
| MVR | 273 | 31.9% | 34.1% | 1.729 |
| CMR | 266 | 33.8% | 31.6% | 1.613 |
| LRL | 266 | 29.7% | 27.8% | 1.874 |
| WO | 253 | 30.0% | 28.5% | 1.872 |
| RP | 244 | 31.1% | 31.1% | 1.806 |

No single track stands out once sample size is considered. Every track's table is available on the app's Historical predictions page.

### Hong Kong test split
958 races, 12,017 runners. The Hong Kong-only row is the earlier saved result, kept as the historical baseline and not rerun.

| Model | Top-pick accuracy | Race log loss |
|---|---|---|
| **Hong Kong-only logistic regression (earlier baseline, 26 features)** | **22.7%** | **2.269** |
| TabNet, Equibase + Hong Kong, shared features | 22.0% [19.6, 24.8] | 2.340 [2.280, 2.395] |
| Logistic regression, Equibase + Hong Kong, shared features | 18.9% [16.3, 21.4] | 2.330 [2.286, 2.372] |
| Random guess | 8.1% expected | 2.522 |

The combined models did worse on Hong Kong than the Hong Kong-only model. They lack its Hong Kong-specific features, such as official rating and race class. Hong Kong's history also covers only starts within the data window, while Equibase's comes from lifetime records, so the shared columns are not perfectly equivalent.

## Full-history model
After the test result was recorded, the frozen choice was refitted on all 35,741 eligible Equibase races (264,399 runners), with a training cutoff of 2023-12-31.

- **No performance figure exists for it.** Every eligible race is in its training data, so any score on those races would only measure memory.
- **It does not include Hong Kong races.** The chosen model uses Equibase features that Hong Kong does not have, and adding Hong Kong did not help on validation.
- **It has not scored any race.** The project has no later race card from an authorized source.
- **Historical predictions never use it.** The app shows only the saved predictions from the model trained up to 2023-08-31.

## Rights
The project owner confirms that Equibase provided the 2023 dataset for academic research. Training went ahead on that basis.

No written licence text was available to review. The files supplied with the data state no restriction on machine learning, model retention or redistribution, but that is not proof that no terms exist, so this project stays cautious:

- Original data, derived datasets, row-level predictions and trained weights stay on the owner's machine.
- This repository holds code, documentation and aggregate results only. Its screenshots show no Equibase runner rows.
- The models are for academic research. They are not for live use or wagering.

The app's production training gate (`models/training_gate.py`) is unchanged and still blocks production training, because its licence and independent-label evidence do not exist. This work ran as a separate, inactive experiment with its own fail-closed check, and no model was activated.

## Limitations
- **One year of data:** the test period is November and December 2023, so seasonal effects can't be separated, and the tracks running in those months differ from the rest of the year.
- **Labels come from one source:** official charts and past-performance lines are both Equibase products, so results are not independently verified.
- **Not a betting system:** the model did not beat the morning-line favourite's top-pick rate, final odds were not compared, and no profit was tested.
- **Card timing:** file dates are the only evidence that a card existed before race day.
- **Jockey and trainer records start in January 2023,** so they are thin early in the year.
- **Single run:** the numbers come from one seed and one test scoring.

## Reproduce
You need the Equibase 2023 files from Equibase, imported with `tools/equibase_dataset_v1.py`, and the Hong Kong dataset built as described in the README. The Equibase steps can't run from this repository alone.

```powershell
& $py tools\multisource_dataset_v1.py --equibase-db <equibase_2023.sqlite3> --label-tiers <label_tiers.csv> --card-timestamps <card_timestamps.csv> --hk-dataset <hk dataset folder> --out <folder outside the project>
& $py tools\multisource_training_v1.py --dataset <dataset folder> --out <folder outside the project> --hk-experiment <hk experiment folder>
```

- `label_tiers.csv` has the columns `race_key` and `tier`; `card_timestamps.csv` has `card_key`, `card_date` and `file_ts`. They record each race's label check and each card file's last-written time. The earlier one-off review scripts that produced them are not in this repository, so another user would need to recreate them from the rules above.
- Each run writes a new folder and is a new look at the test split, so don't tune on test results.
- Without these files, `/ai-demo/research` and `/ai-demo/future` explain what is missing.
- To use a rebuild, set both `OAKLAWN_RESEARCH_DATASET_DIR` and `OAKLAWN_RESEARCH_EXPERIMENT_DIR` before starting the app.

The code and its tests run on synthetic data with no licensed files: `& $py -m unittest tests.test_multisource_v1 tests.test_research_demo`.
