# Progress

## Now
**Milestone:** M5: Churn. **Step:** M4 done 2026-12-01; running M5 next (D21: no pause).
**Timebox:** M5 tuning = one small LightGBM grid on val; no iterating on val beyond that.

**Next steps, in order**
1. **M5 Churn (90d)** (D5). Files: `ml/evaluation/metrics.py` (shared metrics + bootstrap CI helper), `ml/churn/{__init__,train}.py`, `tests/test_churn.py`, `reports/churn.md` + `reports/figures/churn_*.png`; add `lightgbm`.
   - Data: train = snapshots at `training_cutoffs(VAL_CUTOFF)` (01-14, 02-13, 03-15), eval = val snapshot. Test untouched (M9).
   - First: adversarial validation train vs val (AUC ≫ 0.5 = shift); compare feature sets (all 26 vs window/rate-only).
   - Models: majority baseline, recency-only baseline (score = recency_days), logistic regression (scaled), LightGBM. Pick on val ROC-AUC (all customers AND recency ≤ 90 d slice); calibrate the winner on val (no CV across stacked snapshots; group by CustomerID if CV is ever needed).
   - Log every run to MLflow experiment `churn`; save the chosen model config so M9 can refit on `training_cutoffs(TEST_CUTOFF)` and `training_cutoffs(SCORE_CUTOFF)`.
   - Step eval: val ROC-AUC / PR-AUC / Brier vs recency baseline, both slices.
2. **M6 CLV (90d revenue)** (D6): baseline trailing spend, LightGBM Tweedie, hurdle = (1 − p_churn) × E[spend | active]; MAE, RMSE, Spearman, top-decile capture on val.
3. **M7 Recommendations** (D8), **M8 Forecast** (D9), **M9 System eval + batch scoring**, **M10 Deploy**, **M11 Monitor**, **M12 Report** (D21: run through without pausing).

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |
| 2026-12-01 | M2 business EDA | notebook 03 runs clean (6.5 s) | 69 findings → `reports/eda_findings.json` | 90-day horizon confirmed (86% of gaps ≤ 90 d). Churn base rate 0.443 / 0.524 / 0.430 at train/val/test cutoffs. Top 20% customers = 74% revenue. Notebook 02 = pipeline output check (validation 0 failures on disk). |
| 2026-12-01 | M3 feature snapshots | tests 46/46 green (18 new) | churn base rate 0.443 / 0.524 / 0.430 (train-last / val / test) = EDA D | 25,982 rows over 10 cutoffs, 26 features, 0 NaN; restored reversals 243 / 303 / 237; build 1.8 s. Covariate shift: median tenure 44 → 125 → 194 d (train → val → test). Recently active (≤ 90 d) share: val 70.7%, test 56.2%; their churn 0.445 / 0.310. Tests now 46. |
| 2026-12-01 | M4 segmentation (K-Means k=4) | silhouette 0.248, stability ARI 0.815 | segment-only churn AUC 0.712 (val) | Champions / At Risk / New / Lost: next-90d churn 0.20 / 0.55 / 0.60 / 0.75; val model → score transfer ARI 0.40, so production refits on the scoring snapshot. Tests 53. |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [x] M3 Feature snapshots (2026-12-01)
- [x] M4 Segmentation (2026-12-01)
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
