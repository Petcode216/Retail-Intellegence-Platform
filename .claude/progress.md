# Progress

## Now
**Milestone:** M4: Segmentation. **Step:** none in flight: M3 done 2026-12-01, waiting on Phát's review, commit OK and go for M4.
**Timebox:** k search 2..10 once; no further tuning.

**Next steps, in order**
1. **M4 Segmentation** (K-Means, D7). Input: `data/features/snapshots.parquet` (build: `uv run python -m ml.features.snapshot`).
   - **Dependencies:** add `scikit-learn` and `mlflow` (D10: start tracking here) with `uv add`.
   - **Artifacts location (decide + record):** set the MLflow tracking URI explicitly in `ml/tracking.py` (e.g. sqlite `mlflow.db` + `mlruns/` artifacts at repo root, both already gitignored). If fitted models are also saved under `ml/models/`, first add an ignore rule like data/ (ignore files, keep folders + `.gitkeep`). After the first logged run, run `git check-ignore` on everything MLflow wrote.
   - **Files:** `ml/tracking.py` (MLflow helper: experiment per model, logs params, metrics, data hash of snapshots.parquet), `ml/segmentation/{__init__,train}.py`, `tests/test_segmentation.py`, `reports/segmentation.md` + `reports/figures/seg_*.png`.
   - **Method:** cluster features = log1p of recency_days, n_purchase_days, monetary, aov, distinct_products, tenure_days (tenure needed for "New Customers") → StandardScaler → K-Means for k = 2..10. Pick k by silhouette + Davies-Bouldin + bootstrap stability (ARI across resamples). Name clusters from centroid profiles with the UI vocabulary (D7). PCA 2-D coordinates for the UI's clusterX/clusterY.
   - **Fit where:** fit + evaluate on the **val** snapshot (2011-06-13): plan.md's eval (do segments separate next-90-day churn and revenue?) needs labels. Then apply to the scoring snapshot (2011-12-10); because features drift with history length (D20), also check how many scoring customers land in each segment vs val, and decide whether production refits on the scoring snapshot with the same k and naming. Test snapshot untouched until M9.
   - **Step eval:** silhouette, Davies-Bouldin, stability ARI; churn rate and mean revenue_90d per segment on val (segments should differ clearly). Log to MLflow; add the row to the eval history.
2. **M5 Churn** (D5): first measure train→val covariate shift (adversarial validation: classifier separating train vs val rows; AUC ≫ 0.5 = shift); compare cumulative vs window/rate feature sets; baselines (majority, recency-only) → logistic regression → LightGBM; calibration.
   - **No CV across stacked snapshots:** the same customer appears in the 01-14, 02-13 and 03-15 train snapshots with overlapping label windows. Tune and calibrate on the val snapshot (held out), not with random K-fold or `CalibratedClassifierCV`'s internal CV; if any CV is needed inside training, use group folds by `CustomerID`. Check the calibration API docs when building.
   - **Report on the recently active slice too:** long-dormant customers are easy "churned" calls that inflate ROC-AUC. Active ≤ 90 d share: val 70.7% (churn 0.445 vs 0.524 overall), test 56.2% (churn 0.310 vs 0.430). Every churn metric is reported for all customers AND for recency ≤ 90 d; the model-vs-recency-baseline comparison that matters is on that slice.
3. **M6 CLV** (D6).

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |
| 2026-12-01 | M2 business EDA | notebook 03 runs clean (6.5 s) | 69 findings → `reports/eda_findings.json` | 90-day horizon confirmed (86% of gaps ≤ 90 d). Churn base rate 0.443 / 0.524 / 0.430 at train/val/test cutoffs. Top 20% customers = 74% revenue. Notebook 02 = pipeline output check (validation 0 failures on disk). |
| 2026-12-01 | M3 feature snapshots | tests 46/46 green (18 new) | churn base rate 0.443 / 0.524 / 0.430 (train-last / val / test) = EDA D | 25,982 rows over 10 cutoffs, 26 features, 0 NaN; restored reversals 243 / 303 / 237; build 1.8 s. Covariate shift: median tenure 44 → 125 → 194 d (train → val → test). Recently active (≤ 90 d) share: val 70.7%, test 56.2%; their churn 0.445 / 0.310. Tests now 46. |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [x] M3 Feature snapshots (2026-12-01)
- [ ] M4 Segmentation
- [ ] M5 Churn (90d)
- [ ] M6 CLV (90d)
- [ ] M7 Recommendations
- [ ] M8 Sales forecast
- [ ] M9 System eval + batch scoring
- [ ] M10 Deploy (decide with Phát)
- [ ] M11 Monitor (decide with Phát)
- [ ] M12 Report

## Open questions
- UI wording: the label is 90-day *inactivity* (53% of "churners" return later). Keep the UI name "churn probability" or rename to "inactivity risk"? Decide by M9 (affects `src/lib/types.ts` copy only).
- The UI's `Product.category` has no source in the data. Derive from descriptions (keywords/clustering) or drop the field? Decide at M7 or M10.
- Quiz answers from the M1 and M2 summaries (async): log any gaps in lesson.md at the next close.
