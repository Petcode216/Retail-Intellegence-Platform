# Customer segmentation (M4)

> Code: `ml/segmentation/train.py` · Run: `uv run python -m ml.segmentation.train` · Numbers: `reports/segmentation_metrics.json` · MLflow experiment `segmentation`
> Fit + evaluated on the **val** snapshot (cutoff 2011-06-13, 2,815 customers); production refit on the **scoring** snapshot (2011-12-10, 4,324 customers). Decisions: D7, D22.

## Result
**4 segments** from K-Means on log-scaled, standardized recency, purchase days, spend, order value, product breadth and tenure.

| Segment (val) | Share | Median recency | Median purchase days | Median spend | Median tenure | Next-90-day churn | Mean next-90-day revenue |
|---|---|---|---|---|---|---|---|
| Champions | 24.6% | 17 d | 5 | £1,665 | 181 d | **19.9%** | £1,623 |
| At Risk | 36.8% | 76 d | 2 | £546 | 123 d | 55.4% | £279 |
| New Customers | 13.0% | 19 d | 1 | £321 | 25 d | 60.4% | £182 |
| Lost Customers | 25.6% | 102 d | 1 | £165 | 118 d | **75.2%** | £81 |

The segments **predict** behavior they were never trained on: churn ranges from 20% to 75% and next-quarter revenue from £81 to £1,623 per customer. Segment membership alone ranks next-90-day churners with ROC-AUC **0.712** (0.5 = no information).

## How k was chosen
| k | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette | 0.309 | 0.306 | **0.248** | 0.225 | 0.226 | 0.221 | 0.222 |
| Stability (bootstrap ARI) | 0.960 | 0.955 | **0.815** | 0.769 | 0.822 | 0.770 | 0.728 |

Rule (D22, fixed before the final fit): among actionable k (4–8), keep those with stability ≥ 0.80, take the best silhouette → **k = 4**. k = 6 was the runner-up (also stable, silhouette 0.226). Silhouette is low for every k: customer behavior is a continuum, not natural blobs, so segments are a useful partition rather than discovered "types". k = 2–3 separate better but are too coarse to act on.

## Production segments (scoring snapshot, 2011-12-10)
| Segment | Share | Median recency | Median purchase days | Median spend | Median tenure |
|---|---|---|---|---|---|
| Champions | 21.9% | 11 d | 7 | £2,898 | 335 d |
| At Risk | 34.2% | 66 d | 3 | £919 | 262 d |
| New Customers | 18.9% | 30 d | 1 | £337 | 45 d |
| Lost Customers | 25.0% | 213 d | 1 | £220 | 260 d |

**Why refit for production:** features grow with history length (D20). The val model applied to the scoring snapshot agrees with a scoring-snapshot refit only at ARI **0.40**, so the val model would mislabel many of today's customers. Production uses the refit with the same k, features and naming rule; the names come out the same.

## Notes for the UI
- The UI's `SegmentName` has 6 names; 4 are used (no "Loyal Customers", no "Potential Loyalists"). No type change needed.
- `clusterX / clusterY` = first two principal components of the scaled features (72.5% of variance on val).

## Figures
![k search](figures/seg_k_search.png)
![Segment map](figures/seg_map.png)
![Outcomes by segment](figures/seg_outcomes.png)
