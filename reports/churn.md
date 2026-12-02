# Churn (90-day inactivity) model selection (M5)

> Code: `ml/churn/train.py` · Run: `uv run python -m ml.churn.train` · Numbers: `reports/churn_metrics.json` · MLflow experiment `churn` (28 runs)
> Train: snapshots 2011-01-14, 02-13, 03-15 (4,379 rows). Select on: val snapshot 2011-06-13 (2,815 customers; 70.7% bought in the last 90 days). Test is untouched until M9. Decisions: D5, D23.

## Result
**Selected: logistic regression on 18 window/rate features** (`logreg_window_rate`).

| Model (val) | ROC-AUC, all | ROC-AUC, active ≤ 90 d | Brier, all |
|---|---|---|---|
| Majority class | 0.500 | 0.500 | 0.259 |
| Recency only (baseline) | 0.672 [0.651, 0.691] | 0.615 [0.591, 0.639] | 0.232 |
| Logistic regression, all 26 features | 0.757 | 0.761 | 0.207 |
| Best LightGBM (window/rate, 31 leaves, 200 trees) | 0.756 | 0.761 | — |
| **Logistic regression, window/rate (selected)** | **0.760 [0.742, 0.777]** | **0.763 [0.743, 0.783]** | **0.206** |

[95% bootstrap intervals.] On the recently active customers (the ones a retention campaign targets), the model beats recency-only by **+0.15 AUC** (paired bootstrap 95% CI **[+0.125, +0.174]**). LightGBM did not beat the linear model: with ~4.4k training rows and strong shift, extra flexibility bought nothing.

## Shift between training and validation (adversarial validation)
A classifier separates training rows from val rows almost perfectly: **AUC 0.999** with all features, **0.987** with window/rate features only. Top shift drivers: `gap_mean`, `tenure_days`, `first_seen_in_first_month`. Training snapshots have 44–104 days of history, val has 194, so gap statistics and tenure live on different scales. The models still rank well because the strongest signals (recent orders, spend rate, gaps) keep their *direction*; but the shift explains the calibration error below.

## Calibration
ECE **0.094**: predictions average 43% but 52% of val customers churned. The model learned the training-period base rate (≈ 0.43) and val (Jun–Sep, the summer lull) churns more. No post-hoc calibrator is fitted on val (D23): its base rate is seasonal and the test window (Sep–Dec) has 0.43 again, so a val-fitted calibrator would push test probabilities the wrong way. Calibration is re-measured on test in M9 after the refit.

## Drivers (standardized coefficients)
Most protective: orders in the last 90 days, spend per month, regular gaps. Raising churn: being a one-time buyer, long average gaps. Correlated features (gap mean vs median) split their effect with opposite signs, so single coefficients should not be read in isolation.

## Figures
![Leaderboard](figures/churn_leaderboard.png)
![Reliability](figures/churn_reliability.png)
![Coefficients](figures/churn_coefficients.png)
