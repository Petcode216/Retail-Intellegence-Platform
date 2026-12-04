# System evaluation on the held-out test set (M9a)

> Code: `ml/evaluation/system_eval.py` · Run: `uv run python -m ml.evaluation.system_eval` · Numbers: `reports/system_eval_metrics.json` · MLflow experiment `system_eval`
> Protocol pre-registered in **D27** before any test number was computed: refits, baselines, metrics, slices, pass criteria, risk bands. Test snapshot: cutoff **2011-09-11**, labels from the next 90 days (Sep–Dec 2011, the Q4 surge). Churn and CLV were refit on the six snapshots 2011-01-14 … 06-13 (12,062 rows) and scored on 3,364 customers. Brackets = 95% bootstrap CIs (1,000 resamples; gains are paired).

## Verdict: all five pre-registered criteria pass

| Criterion (D27) | Result | Pass |
|---|---|---|
| Churn: active-slice ROC-AUC gain over recency-only, CI excludes 0 | +0.137, CI [+0.106, +0.165] | ✅ |
| CLV: Spearman gain over trailing spend, CI excludes 0 | +0.076, CI [+0.054, +0.099] | ✅ |
| Recs: discovery NDCG@10 gain over popularity, CI excludes 0 | +0.051, CI [+0.044, +0.058] | ✅ |
| Forecast: 30-day holdout WAPE below seasonal naive | 17.9% vs 25.6% | ✅ |
| Segments: segment-only churn AUC on test > 0.6 | 0.700 | ✅ |

## Churn (90-day inactivity), logistic regression
| Test | ROC-AUC | PR-AUC | Brier | ECE | Observed / mean predicted |
|---|---|---|---|---|---|
| All, model | **0.740** [0.724, 0.757] | 0.640 | 0.213 | 0.090 | 0.43 / 0.52 |
| All, recency-only | 0.684 [0.667, 0.701] | 0.591 | 0.235 | 0.107 | 0.43 / 0.54 |
| Active ≤ 90 d, model | **0.740** [0.716, 0.763] | 0.516 | 0.187 | 0.057 | 0.31 / 0.37 |
| Active ≤ 90 d, recency-only | 0.603 [0.576, 0.630] | 0.395 | 0.229 | 0.138 | 0.31 / 0.45 |

- **Generalizes:** test AUC 0.740 vs val 0.760, a small drop across a season change.
- **Calibration flips direction, as D23 predicted:** on val the model under-predicted (0.43 vs 0.52); refit with the summer snapshots, it now over-predicts the Q4 test window (0.52 vs 0.43). Probabilities shipped raw (D27); the base rate drifts with the season, so the UI should treat them as a ranking plus rough level. Recalibrating on the most recent labeled snapshot is the M11 recommendation.
- **Slices (test ROC-AUC, model vs baseline):** export 0.783 vs 0.710; UK 0.735 vs 0.681; repeat buyers 0.723 vs 0.648 but **one-time buyers only 0.579** (one purchase carries little signal); Champions 0.753 vs 0.479; Lost 0.573. The model is weakest exactly where history is thinnest.

## CLV (90-day revenue), Tweedie LightGBM
| Test | MAE (£) | Spearman | Top-10% capture | Predicted / actual total |
|---|---|---|---|---|
| Model | **535** [459, 626] | **0.522** [0.497, 0.550] | 55.8% (oracle 66.5%) | 0.66 |
| Trailing 90-day spend | 586 [509, 682] | 0.446 [0.416, 0.477] | 52.7% | 0.70 |

- **MAE gain is significant on test:** £51, CI [£24, £84] (it wasn't on val).
- **Totals under-predict by 34%:** the Q4 surge sits outside anything the training windows saw; the baseline misses by 30% too. For budgeting in Q4, scale by a seasonal factor (not done: it would be tuned on test).
- **Weak slices:** one-time buyers (Spearman 0.15), Lost customers (0.07): little signal to rank on; strong: first-seen-Dec-2010 customers (0.72), Champions (0.66).

## Recommendations
| Test (truth = purchases 2011-09-11 → 12-10) | NDCG@10 | Hit rate@10 | Coverage |
|---|---|---|---|
| All purchases, buy-again | **0.381** [0.368, 0.395] | 83% | 46% |
| All purchases, popularity | 0.113 | 55% | — |
| New-to-customer, item-CF (binary, 20 nbrs) | **0.106** [0.099, 0.114] | 47% | 36% |
| New-to-customer, popularity | 0.055 | 34% | — |

## Forecast holdout (origin 2011-11-09, 30 days to 2011-12-08)
| | WAPE 7 d | WAPE 30 d | Bias 30 d | 30-day total error |
|---|---|---|---|---|
| ARIMAX + weekday (selected) | 21.8% | **17.9%** | −7.4% | 7.4% |
| Seasonal naive | **19.1%** | 25.6% | +1.3% | 1.3% |

- Over 30 days the model is clearly better day by day; over the **first week the naive forecast was better** (Nov's steep climb was already in "last week"). The naive 30-day *total* landed closer by chance: its daily over- and under-shoots cancel.
- **80% interval coverage: 92%** (target 80%): the backtest-derived intervals are conservative (too wide) in Q4.

## Segments on test
K-Means (k = 4, M4 rule) fit on the test snapshot's own features: churn Champions 12.5% · At Risk 41.7% · New 49.0% · Lost 62.9%; segment-only churn AUC 0.700.

## Figures
![Churn calibration on test](figures/se_churn_reliability.png)
![Churn AUC by slice](figures/se_churn_slices.png)
![Forecast holdout](figures/se_forecast_holdout.png)
