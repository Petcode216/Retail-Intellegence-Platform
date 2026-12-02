# CLV: 90-day customer value model selection (M6)

> Code: `ml/clv/train.py` · Run: `uv run python -m ml.clv.train` · Numbers: `reports/clv_metrics.json` · MLflow experiment `clv` (14 runs)
> Target: revenue in [T, T+90d). Train: snapshots 2011-01-14, 02-13, 03-15 (4,379 rows). Select on val 2011-06-13 (2,815 customers; mean £547, 52% spend nothing). Decisions: D6, D24.

## Result
**Selected: LightGBM with Tweedie loss** (all 26 features, 15 leaves, variance power 1.5, 300 trees).

| Model (val, all customers) | MAE (£) | RMSE (£) | Spearman | Top-10% capture | Predicted / actual total |
|---|---|---|---|---|---|
| Zero for everyone | 547 | 2,631 | — | 14% | 0.00 |
| Spend rate × 3 | 599 | 1,573 | 0.467 | 57% | 1.60 |
| Trailing 90-day spend (baseline) | 440 [390, 496] | 1,589 | 0.465 | 59% | 1.10 |
| Hurdle (P(active) × spend if active) | 442 | 1,608 | 0.532 | 61% | 1.08 |
| **Tweedie LightGBM (selected)** | **425 [373, 478]** | **1,563** | **0.533** | **61%** | **1.01** |
| Perfect ranking (oracle) | — | — | — | 70% | — |

## What the model adds (honest reading)
- **MAE:** £15 better than "last quarter repeats", but the paired bootstrap interval of the gain is **[−£11, +£38]**: not significant. Past spend already carries most of the level information.
- **Ranking:** Spearman +0.068, paired 95% CI **[+0.042, +0.093]**: the model orders customers clearly better than the baseline. That's the useful part for targeting (who is worth a retention budget).
- **Totals:** predicted total revenue is within **0.6%** of actual (baseline +9.5%), which matters when CLV is summed into a forecast or a budget.
- The **hurdle model** reused the M5 churn model; it ranked as well as Tweedie but its churn part under-predicts churn on val (M5's base-rate shift), inflating totals (×1.08).
- Selection rule (D24): lowest MAE among models that also beat the trailing baseline on Spearman **and** top-decile capture. Without the gate, "predict 0" looks competitive on MAE for a zero-heavy target while ranking nobody.

## Figures
![Leaderboard](figures/clv_leaderboard.png)
![Decile lift](figures/clv_deciles.png)
