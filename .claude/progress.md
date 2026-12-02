# Progress

## Now
**Milestone:** M9: System eval + batch scoring. **Step:** M9a (system eval) done 2026-12-02; M9b (batch scoring) next.
**Timebox:** test set used once per model; no changes to model choices after seeing test results (findings go to the report).

**Next steps, in order**
1. **M9b Batch scoring** (M9a system eval DONE: `reports/system_eval.md`). Details below still apply to 9b.
   **(original M9 spec)** **M9 System eval + batch scoring.** Files: `ml/evaluation/system_eval.py` (test-set evaluation of all models, once), `ml/scoring/{__init__,batch}.py` (production predictions at 2011-12-10 → `data/predictions/*.parquet` + `*.json` shaped like `src/lib/types.ts`), tests, `reports/system_eval.md` + figures.
   - Churn: refit selected config on training_cutoffs(TEST) → test snapshot (2011-09-11): ROC-AUC, PR-AUC, Brier, ECE with bootstrap CIs; all + active slice; vs recency baseline refit the same way; error analysis by slice (UK/export, one-time vs repeat, segment, tenure band); reliability.
   - CLV: same refit/test; MAE, Spearman, top-decile capture vs trailing baseline, CIs; slices.
   - Recommendations: fit at TEST cutoff, truth = [test, +90d): both tracks vs baselines.
   - Forecast: holdout origin 2011-11-09, 30 days (to 2011-12-08): WAPE vs seasonal naive, interval coverage.
   - Segmentation: production segments already from M4; report segment churn rates on test (apply refit-on-test-cutoff? keep simple: separation on test).
   - Batch scoring: production refit on training_cutoffs(SCORE) → churn probability + risk level, CLV 90d, segment, top-10 discovery recommendations for all 4,324 customers; 7/30-day forecast from 2011-12-10 with intervals; product stats + bought-together; KPIs. Record model versions + metrics for the monitoring page.
2. **M10 Deploy** (FastAPI serving the batch predictions, Docker, local only per D21), **M11 Monitor** (PSI drift + prediction distribution), **M12 Report**.

## For Phát's review (kept current at every milestone close; read this first)
**Decisions made without your sign-off (D21 autonomous run):** D22 segmentation k = 4 (not 6) + production refit · D23 churn = logistic regression on window/rate features, no calibrator · D24 CLV = Tweedie LightGBM behind a ranking gate · D25 recs = buy-again (repeats) + item-CF (discovery) · D26 forecast = ARIMAX with weekday dummies, structural zeros · D27 pre-registered test protocol, risk bands = probability thirds.
**Bugs found and fixed along the way:** churn tie-break picked by row order (fixed to a deterministic sort + test, D23) · `recommend()` padded short lists with excluded products (fixed + test) · pandas 3 `concat` with an empty frame turned money columns into `object` (fixed in `history_at` + tests) · cohort retention counted the 9-day Dec 2011 as a month (D16).
**Corrections to earlier statements:** reversed orders total £424k, not £436k; the third-largest reversed line was 60 picnic baskets at £649.50 (not "12,540 units") (D14, fixed in commit 0ca3411; 5e19dbd keeps the old text).
**Test results to look at first:** `reports/system_eval.md`: all 5 pre-registered criteria pass; churn probabilities over-predict in Q4 (raw, by design D27); CLV totals 34% low in Q4; seasonal naive beat the forecast over the first week.
**Open questions for you:** UI wording "churn probability" vs "90-day inactivity risk" (53% of churners come back) · `Product.category` has no source in the data (derive from descriptions or drop) · UI segment list shows 4 of its 6 names.
**Quizzes (answer any time):**
- M1: a customer buys 6 on Jan 10 and 6 on Jan 20, cancels 6 on Jan 25: which purchase is removed, and what changes with `direction="forward"`? · Why does `python ml/pipeline/clean.py` work now but failed before?
- M2: why did every cohort's last cell show 7–12% retention, and what would a churn model trained on monthly activity have learned?
- M3: a customer's only pre-06-13 purchase was placed 06-08 and cancelled 06-20: in the 06-13 snapshot? `monetary`? `churn_90d` if nothing else until December? Why is `history_days` not a model input?
- M4: silhouette was best at k = 2–3; why choose k = 4, and why does production refit on the 12-10 snapshot instead of reusing the val model?
- M5: the train-vs-val adversarial AUC was 0.999, yet val ROC-AUC was 0.76: how can both be true, and which metric suffered from the shift?
- M6: predicting £0 for everyone has a competitive MAE here. Why, and what stops it from being selected?
- M7: why does "buy again" beat collaborative filtering on all purchases but can't compete on the discovery track?
- M8: why is MAPE a bad metric for this series, and why do all models under-forecast Jul–Nov?

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |
| 2026-12-01 | M2 business EDA | notebook 03 runs clean (6.5 s) | 69 findings → `reports/eda_findings.json` | 90-day horizon confirmed (86% of gaps ≤ 90 d). Churn base rate 0.443 / 0.524 / 0.430 at train/val/test cutoffs. Top 20% customers = 74% revenue. Notebook 02 = pipeline output check (validation 0 failures on disk). |
| 2026-12-01 | M3 feature snapshots | tests 46/46 green (18 new) | churn base rate 0.443 / 0.524 / 0.430 (train-last / val / test) = EDA D | 25,982 rows over 10 cutoffs, 26 features, 0 NaN; restored reversals 243 / 303 / 237; build 1.8 s. Covariate shift: median tenure 44 → 125 → 194 d (train → val → test). Recently active (≤ 90 d) share: val 70.7%, test 56.2%; their churn 0.445 / 0.310. Tests now 46. |
| 2026-12-01 | M4 segmentation (K-Means k=4) | silhouette 0.248, stability ARI 0.815 | segment-only churn AUC 0.712 (val) | Champions / At Risk / New / Lost: next-90d churn 0.20 / 0.55 / 0.60 / 0.75; val model → score transfer ARI 0.40, so production refits on the scoring snapshot. Tests 53. |
| 2026-12-02 | M5 churn selection (logreg, 18 window/rate features) | val ROC-AUC 0.760 [0.742, 0.777] all / 0.763 active | Brier 0.206, ECE 0.094 | recency-only 0.672 / 0.615; gain on active +0.15 [0.125, 0.174]; best LightGBM 0.756 / 0.761; train-vs-val adversarial AUC 0.999. Tests 63. |
| 2026-12-02 | M6 CLV selection (LightGBM Tweedie) | val MAE £425 [373, 478] vs trailing £440 (gain CI [−11, +38]) | Spearman 0.533 vs 0.465 (gain CI [+0.042, +0.093]) | top-10% capture 61% (oracle 70%); total pred/actual 1.006; hurdle 442 MAE. Tests 67. |
| 2026-12-02 | M7 recommendations | repeats: buy-again NDCG@10 0.411, hit 88% (popularity 0.158) | discovery: item-CF NDCG@10 0.139, hit 55% (popularity 0.072) | 1,341 val customers; catalog coverage 32% (discovery); 6,420 bought-together pairs. Tests 74. |
| 2026-12-02 | M8 forecast (ARIMAX + weekday dummies) | WAPE 32.5% (7 d) / 32.3% (30 d) | seasonal naive 38.8% / 41.3% | 15 weekly origins Jul–Oct; bias −14.5% (Q4 climb); 30-day total error 15.6%; 80% interval × [0.64, 1.88] week 1. Tests 83. |
| 2026-12-02 | M9a system eval on TEST (once, D27) | all 5 pre-registered criteria pass | churn AUC 0.740 (active 0.740 vs recency 0.603); CLV Spearman 0.522 vs 0.446, MAE £535 vs £586 | recs discovery NDCG 0.106 vs 0.055, buy-again 0.381; forecast 30-d WAPE 17.9% vs naive 25.6% (naive better at 7 d); churn over-predicts in Q4 (0.52 vs 0.43); CLV totals −34% (Q4); interval coverage 92%. Tests 87. |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [x] M3 Feature snapshots (2026-12-01)
- [x] M4 Segmentation (2026-12-01)
- [x] M5 Churn (90d) (2026-12-02)
- [x] M6 CLV (90d) (2026-12-02)
- [x] M7 Recommendations (2026-12-02)
- [x] M8 Sales forecast (2026-12-02)
- [ ] M9 System eval + batch scoring
- [ ] M10 Deploy (decide with Phát)
- [ ] M11 Monitor (decide with Phát)
- [ ] M12 Report

## Open questions
- UI wording: the label is 90-day *inactivity* (53% of "churners" return later). Keep the UI name "churn probability" or rename to "inactivity risk"? Decide by M9 (affects `src/lib/types.ts` copy only).
- The UI's `Product.category` has no source in the data. Derive from descriptions (keywords/clustering) or drop the field? Decide at M7 or M10.
- Quiz answers from the M1 and M2 summaries (async): log any gaps in lesson.md at the next close.
