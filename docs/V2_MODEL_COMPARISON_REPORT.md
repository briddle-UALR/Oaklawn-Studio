# V2.7 model comparison report

Run `v2_batch2_20261201T172757Z` on dataset `v2_feature_dataset_dfad371ab5b6` (stage `v27` of `tools/v2_experiments.py`). **The November–December 2023 test split stayed closed:** its rows and labels are dropped on load.

## Protocol
- **Evaluation:** train on January–August, score once on September–October (6,556 races, 48,940 runners). This is the same period as V1's validation, and V1's result is reproduced exactly.
- **Choices on the inner split only:** every hyperparameter and stopping point was chosen on January–June → July–August. This covers the logistic C, CatBoost iterations (early stopping, then scaled to the full period) and TabNet epochs (early stopping, then a refit for that many epochs).
- **Features:** each configuration was selected using January–August data only (see [V2_FEATURE_SELECTION_REPORT.md](V2_FEATURE_SELECTION_REPORT.md)).
- **Normalization:** probabilities are normalized within each race. Every prediction passes the checks (finite, non-negative, summing to 1 in every race, exactly one winner per race).
- **Limited grid (owner instruction):** core 30, optimized 60, full 207 and the best no-market set. Extra tuning and seeds only for a family within 0.005 log loss of the best logistic model.
  - CatBoost qualified, so it also got depth 8 and two more seeds.
  - TabNet did not qualify (+0.035), so it got no extra runs.
- **Hardware:** CatBoost ran on the GPU, an RTX 3050 Ti Laptop with 4 GB (this machine has no RTX 3090). TabNet ran on the CPU, because the installed PyTorch has no CUDA support and reinstalling it was ruled out.

## Results (September–October 2023)
Brackets are 95% bootstrap intervals over races. ECE is the expected calibration error over 10 equal-count bins.

| Model | Features | Race log loss | Top pick | Top-3 coverage | Race Brier | ECE | Train time |
|---|---|---|---|---|---|---|---|
| Calibrated morning line | 1 | 1.7577 [1.7405, 1.7737] | 32.7% | 68.5% | 0.7915 | 0.006 | <0.1 s |
| **V1 logistic, original 49** | 49 | 1.7365 [1.7204, 1.7514] | 33.7% | 69.2% | 0.7830 | 0.010 | 1.9 s |
| Logistic, core | 30 | 1.7178 [1.7009, 1.7339] | 34.1% | 69.9% | 0.7774 | 0.007 | 0.6 s |
| Logistic, optimized | 60 | 1.6966 [1.6791, 1.7129] | 34.3% | 70.2% | 0.7714 | 0.006 | 2.9 s |
| Logistic, full | 207 | 1.6908 [1.6728, 1.7072] | 34.4% | 70.6% | 0.7698 | 0.005 | 13.1 s |
| CatBoost, core | 30 | 1.7082 [1.6909, 1.7246] | 33.7% | 69.9% | 0.7759 | 0.005 | 5.2 s (GPU) |
| CatBoost, optimized | 60 | 1.6938 [1.6761, 1.7102] | 34.4% | 70.3% | 0.7715 | 0.006 | 7.0 s (GPU) |
| **CatBoost, full** | 207 | **1.6886** [1.6711, 1.7052] | **34.9%** | 70.5% | 0.7694 | 0.007 | 10.3 s (GPU) |
| CatBoost, full, depth 8 | 207 | 1.6876 | 34.2% | | | | 26.5 s (GPU) |
| CatBoost, full, seeds 7 / 123 | 207 | 1.6870 / 1.6886 | 34.5% / 34.2% | | | | 12 s (GPU) |
| TabNet (V1 architecture), optimized | 60 | 1.7315 [1.7135, 1.7485] | 33.2% | 69.0% | 0.7831 | 0.003 | 235 s (CPU) |
| **No market:** logistic, full | 197 | 1.7081 [1.6912, 1.7236] | 33.9% | 70.3% | 0.7754 | 0.006 | 9.5 s |
| **No market:** CatBoost, full | 197 | **1.7003** [1.6840, 1.7163] | 33.8% | 70.5% | 0.7735 | 0.006 | 13.8 s (GPU) |
| **No market:** TabNet, full | 197 | 1.7797 [1.7647, 1.7940] | 30.6% | 65.7% | 0.7986 | 0.005 | 489 s (CPU) |

**Inference** on the GPU or CPU was under 0.04 ms per race for logistic regression and CatBoost, and 0.08–0.17 ms for TabNet. CatBoost's early stopping chose 448–974 trees. TabNet's early stopping chose 30–35 epochs.

**Peak memory was not captured for these runs.** The Windows call silently returned nothing on 64-bit until its handle type was declared. That is now fixed and tested, but the numbers in this run's files read 0.0 and should be ignored. The earlier stop for low system memory happened during CPU CatBoost training; GPU training avoided it.

## Paired comparisons (same races, September–October)
Δ = first model minus second; negative log loss favours the first.

| Comparison | Δ log loss [95% CI] | Δ top pick [95% CI] |
|---|---|---|
| Logistic full − V1 logistic | **−0.0457** [−0.0519, −0.0396] | +0.7 pts [−0.1, +1.5] |
| Logistic core − V1 logistic | −0.0187 [−0.0237, −0.0132] | +0.4 pts [−0.4, +1.1] |
| CatBoost full − logistic full | −0.0022 [−0.0064, +0.0021] | +0.5 pts [−0.2, +1.2] |
| TabNet optimized − logistic optimized | **+0.0349** [+0.0290, +0.0408] | −1.1 pts [−1.9, −0.3] |
| No-market CatBoost full − V1 logistic (with morning line) | **−0.0362** [−0.0452, −0.0264] | +0.1 pts [−1.0, +1.2] |
| No-market CatBoost full − calibrated morning line | −0.0574 [−0.0691, −0.0451] | +1.1 pts [−0.0, +2.2] |

## Conclusions
- **Best model with the morning line (V2.7 families):** CatBoost, full 207 features, at 1.6886. It is not distinguishable from logistic regression on the same features (Δ −0.0022, interval includes 0), and logistic regression is far simpler. By the rule "do not choose a model just because it is more complex", **the full-feature logistic regression is the practical choice in this stage.** The overall best, including race-aware models, is in [V2_RACE_AWARE_REPORT.md](V2_RACE_AWARE_REPORT.md).
- **Best model without market inputs:** CatBoost, full 197 features, at 1.7003. It beats V1's model *with* the morning line by 0.036 log loss. Its top-pick rate is the same as V1's (33.8% vs 33.7%).
- **TabNet** is clearly worse than logistic regression on the same features, and much slower. Under the staged rule it got no further tuning or seeds. It is not recommended for V2.
- **Feature work matters more than the model.** Moving from V1 to V2 features is worth about 0.046. Moving from logistic regression to CatBoost on the same features is worth about 0.002.
- **Top-pick accuracy barely moves** (33.7% → 34.4–34.9%; the intervals include 0). The gains are mainly in probability quality: log loss, Brier and top-3 coverage.

## Overfitting checks
- **Train sizes:** CatBoost's early stopping on July–August chose a moderate number of trees, and depth 8 and other seeds changed log loss by at most 0.0016. There is no sign of a fragile configuration.
- **Inner vs. final:** C was chosen on the inner split. It was 0.1 for core and optimized and 1.0 for full, so regularization grew where features were few.
- **Fold consistency:** the same ordering (V1 < core < optimized < full) holds on F1, F2 and final in V2.6.
- No result above was used to choose anything evaluated on September–October.
