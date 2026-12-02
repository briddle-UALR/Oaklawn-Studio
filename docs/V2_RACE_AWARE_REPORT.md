# V2.8 race-aware training report

Run `v2_batch2_20261201T172757Z` (stage `v28`). The November–December test split stayed closed.

## Models
- **Conditional logit** (`ConditionalLogit`): the probability of each runner is `exp(x·w) / Σ_race exp(x·w)`, fitted by maximizing the race-winner likelihood (L-BFGS, L2 penalty chosen on the inner split from 1e-4, 1e-3 and 1e-2). Preprocessing (median imputation, clipping to training quantiles, missing indicators, standardization) is fitted on training rows only. A synthetic test checks its gradient numerically.
- **CatBoost grouped objective** (`QuerySoftMax`, group = race): a race-level softmax learned directly. Raw scores become probabilities through a softmax within each race. Iterations come from early stopping on the inner split. Trained on the GPU for the final fold; the earlier F2 runs used the CPU.
- **Reference:** the per-runner logistic regression normalized within the race (V1's method).
- **Calibration (validation-only, chronological):** a temperature `T` (`p ∝ p^(1/T)`, renormalized per race) is fitted on **July–August predictions of a model trained on January–June**. It is then applied to the January–August model's September–October predictions. September–October never influences `T`.

**Checks on every prediction:** exactly one winner and contiguous runner groups per race (checked on load), consistent race and entry identifiers, finite non-negative probabilities, and a sum of 1 within every race, before and after calibration. Ranking scores are never reported as probabilities: CatBoost's grouped scores are converted with a softmax and evaluated by log loss and calibration like every other model.

## Results
### F2 (train January–June, validate July–August)
| Model | Config | Log loss | Calibrated |
|---|---|---|---|
| Conditional logit | core / optimized / extended | 1.6834 / 1.6623 / 1.6589 | 1.6833 / 1.6619 / 1.6586 |
| Conditional logit | no market: core / optimized / extended | 1.7122 / 1.6763 / 1.6718 | 1.7125 / 1.6760 / 1.6717 |
| CatBoost QuerySoftMax | optimized / extended | 1.6592 / 1.6566 | 1.6584 / 1.6561 |
| CatBoost QuerySoftMax | no market, optimized | 1.6712 | 1.6706 |
| Logistic (share) | optimized | 1.6637 | 1.6636 |

### Final (train January–August, validate September–October)
| Model | Features | Log loss [95% CI] | Top pick | Top-3 | Brier | ECE |
|---|---|---|---|---|---|---|
| V1 logistic (reference) | 49 | 1.7365 [1.7204, 1.7514] | 33.7% | 69.2% | 0.7830 | 0.010 |
| Conditional logit, core | 30 | 1.7161 [1.6979, 1.7329] | 33.9% | 69.8% | 0.7768 | 0.008 |
| Conditional logit, optimized | 60 | 1.6959 [1.6773, 1.7130] | 34.6% | 70.5% | 0.7713 | 0.006 |
| Conditional logit, extended | 100 | 1.6918 | | | | |
| Conditional logit, full | 207 | 1.6905 [1.6717, 1.7081] | 34.6% | 70.7% | 0.7695 | 0.006 |
| CatBoost QuerySoftMax, optimized | 60 | 1.6921 [1.6729, 1.7099] | 34.2% | 70.5% | 0.7711 | 0.005 |
| **CatBoost QuerySoftMax, full** | 207 | **1.6853** [1.6667, 1.7023] | 34.3% | **71.1%** | **0.7689** | **0.003** |
| Conditional logit, no market, full | 197 | 1.7061 [1.6880, 1.7231] | 34.0% | 70.3% | 0.7745 | 0.005 |
| **CatBoost QuerySoftMax, no market, full** | 197 | **1.7004** [1.6827, 1.7175] | 33.9% | 70.4% | 0.7739 | 0.004 |
| *Retrospective (actual-starter features), conditional logit* | 248 | *1.6902* | | | | |

**Paired (September–October):**
| Comparison | Δ log loss [95% CI] | Δ top pick |
|---|---|---|
| QuerySoftMax full − V1 logistic | **−0.0512** [−0.0584, −0.0439] | +0.6 pts [−0.3, +1.4] |
| QuerySoftMax full − logistic full | **−0.0055** [−0.0102, −0.0005] | −0.2 pts [−0.9, +0.6] |
| QuerySoftMax full − CatBoost per-runner full | −0.0033 [−0.0068, +0.0000] | −0.7 pts [−1.3, −0.0] |
| Conditional logit full − logistic full | −0.0003 [−0.0027, +0.0021] | +0.2 pts |
| QuerySoftMax full − calibrated morning line | −0.0724 [−0.0811, −0.0635] | **+1.6 pts** [+0.6, +2.5] |
| QuerySoftMax no-market − CatBoost per-runner no-market | +0.0001 [−0.0041, +0.0042] | +0.0 pts |

**Calibration of the best model, before temperature scaling** (deciles of predicted probability): predicted 1.9% → observed 1.2%; 3.4% → 3.0%; 5.0% → 4.8%; 6.8% → 6.9%; 8.9% → 9.9%; 11.4% → 11.4%; 14.4% → 14.4%; 18.4% → 18.6%; 24.5% → 24.8%; 39.3% → 39.0%. Only the lowest decile is slightly over-predicted.

**Temperature scaling did not help.** The chosen temperatures were 1.02–1.08, and the scaled probabilities were 0.0001–0.0008 worse on September–October (for the best model +0.0008 [+0.0002, +0.0015]). The raw race-normalized probabilities are already well calibrated, so **the uncalibrated probabilities are recommended.**

## Breakdown of the best model, compared with V1 (September–October log loss)
| Segment | Races | QuerySoftMax full | V1 |
|---|---|---|---|
| Sprint / route | 4,361 / 2,195 | 1.6828 / 1.6902 | 1.7380 / 1.7335 |
| Dirt / synthetic / turf | 4,568 / 710 / 1,278 | 1.6439 / 1.6755 / 1.8385 | 1.6975 / 1.7175 / 1.8865 |
| Claiming / maiden claiming / maiden special | 2,574 / 847 / 953 | 1.6764 / 1.6588 / 1.7486 | 1.7259 / 1.7219 / 1.8049 |
| Allowance / stakes / starter | 1,540 / 468 / 173 | 1.6963 / 1.6170 / 1.6818 | 1.7469 / 1.6595 / 1.7014 |
| Largest tracks: WO, IND, RP, MNR, PRX, DEL, CMR, BAQ | 247–328 each | better at all 8 | |

The improvement is broad: every segment improves. MNR improves by only 0.002; CMR improves most (0.069). **Oaklawn has no races in September–October**, so these results say nothing about Oaklawn in particular.

## Conclusions
- **Best race-aware model:** CatBoost with the grouped race-softmax objective on the full 207 card-time features, at **1.6853**. It is the best model of the batch, the only one significantly better than the full-feature logistic regression (Δ −0.0055, interval excludes 0), and the best calibrated (ECE 0.003). It picks the winner in 34.3% of races, the same as the other V2 models.
- **The conditional logit gives no gain over per-runner logistic regression** with the same features (Δ −0.0003). The card-field race-relative features already give the linear model the race context.
- **Best without market inputs:** the CatBoost race softmax (1.7004) and per-runner CatBoost (1.7003) are equivalent.
- **The retrospective actual-starter features again add essentially nothing** (1.6902 vs 1.6905 for the card-time conditional logit).
- **Regularization:** the conditional logit chose the largest L2 tested (1e-2) on every configuration. A wider grid is a possible next step, but the gain would likely be small.
