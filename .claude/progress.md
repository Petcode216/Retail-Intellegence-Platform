# Progress

## Now
**Milestone:** M7: Recommendations. **Step:** M6 done 2026-12-02; running M7 next (D21: no pause).
**Timebox:** neighbors k and blend weight: one small grid on val.

**Next steps, in order**
1. **M7 Recommendations** (D8). Files: `ml/recommendation/{__init__,train}.py`, `tests/test_recommendation.py`, `reports/recommendation.md` + figures.
   - Interactions: customer_transactions before T (implicit: customer bought product, weight = log1p(#purchase days)); truth = products bought in [T, T+90d) by customers with history (all items, and new-to-customer items).
   - Candidates: popularity (last 90 d before T), buy-again (customer's own most frequent), item-item cosine CF (sparse matrix), CF + popularity fallback for cold start, hybrid (buy-again ∪ CF).
   - Metrics at k = 10: precision, recall, NDCG, hit rate, catalog coverage; evaluate at val cutoff for selection (test in M9). Also "bought together" pairs (support/lift) for product pages.
2. **M8 Forecast** (D9), **M9 System eval + batch scoring**, **M10 Deploy**, **M11 Monitor**, **M12 Report** (D21).

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |
| 2026-12-01 | M2 business EDA | notebook 03 runs clean (6.5 s) | 69 findings → `reports/eda_findings.json` | 90-day horizon confirmed (86% of gaps ≤ 90 d). Churn base rate 0.443 / 0.524 / 0.430 at train/val/test cutoffs. Top 20% customers = 74% revenue. Notebook 02 = pipeline output check (validation 0 failures on disk). |
| 2026-12-01 | M3 feature snapshots | tests 46/46 green (18 new) | churn base rate 0.443 / 0.524 / 0.430 (train-last / val / test) = EDA D | 25,982 rows over 10 cutoffs, 26 features, 0 NaN; restored reversals 243 / 303 / 237; build 1.8 s. Covariate shift: median tenure 44 → 125 → 194 d (train → val → test). Recently active (≤ 90 d) share: val 70.7%, test 56.2%; their churn 0.445 / 0.310. Tests now 46. |
| 2026-12-01 | M4 segmentation (K-Means k=4) | silhouette 0.248, stability ARI 0.815 | segment-only churn AUC 0.712 (val) | Champions / At Risk / New / Lost: next-90d churn 0.20 / 0.55 / 0.60 / 0.75; val model → score transfer ARI 0.40, so production refits on the scoring snapshot. Tests 53. |
| 2026-12-02 | M5 churn selection (logreg, 18 window/rate features) | val ROC-AUC 0.760 [0.742, 0.777] all / 0.763 active | Brier 0.206, ECE 0.094 | recency-only 0.672 / 0.615; gain on active +0.15 [0.125, 0.174]; best LightGBM 0.756 / 0.761; train-vs-val adversarial AUC 0.999. Tests 63. |
| 2026-12-02 | M6 CLV selection (LightGBM Tweedie) | val MAE £425 [373, 478] vs trailing £440 (gain CI [−11, +38]) | Spearman 0.533 vs 0.465 (gain CI [+0.042, +0.093]) | top-10% capture 61% (oracle 70%); total pred/actual 1.006; hurdle 442 MAE. Tests 67. |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [x] M3 Feature snapshots (2026-12-01)
- [x] M4 Segmentation (2026-12-01)
- [x] M5 Churn (90d) (2026-12-02)
- [x] M6 CLV (90d) (2026-12-02)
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
