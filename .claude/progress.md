# Progress

## Now
**Milestone:** M11: Monitor. **Step:** M10 done 2026-12-03; pre-publish bug sweep + README done 2026-12-04 (D33–D35), PR to `main` pending Phát's yes; M11 next.
**Timebox:** monitoring uses the existing reference (2011-09-11) vs the scoring snapshot (2011-12-10) only; no new models, no retraining in M11.

**Next steps, in order**
1. **M11 Monitor (local).** Files: `ml/monitoring/drift.py` (+ `__init__.py`), `tests/test_drift.py`, `reports/monitoring.md`.
   - PSI per model input: bin the 2011-12-10 snapshot features with the decile edges stored in `data/predictions/drift_reference.json` (reference = 2011-09-11, the last snapshot the production model trained on); same for the churn and CLV score distributions. Status: Stable < 0.1 ≤ Watch < 0.25 ≤ Drifting.
   - Write `data/predictions/drift.json` as `{"models": {"churn": [{feature, psi, status}], "clv": [...]}}`: `backend/app/data.py` already reads it and marks a model Degraded when any input is Drifting; the Monitoring page shows it via `/models`.
   - Serving side: `/api/v1/ops/metrics` (p50/p95 per route) is the latency monitor; note the window cache must be cleared if predictions are ever reloaded into a running API (`Store._window_cache`).
   - Monitoring copy already audited (D34: fake retrain button, "56.2k calls", "24h cadence", "PSI > 0.20" removed). Left for M11: the drift table rows (empty state until drift.json exists), and whether a model with no drift data should say "Healthy" (open question).
   - Report: drift table + retraining trigger rule (e.g. any Drifting churn input or score PSI ≥ 0.25, or a labeled quarter showing AUC below the recency baseline) + label-feedback plan (labels arrive 90 days after scoring).
   - Command `uv run python -m ml.monitoring.drift`. Done when: drift.json written, Monitoring page shows real PSI, tests green, monitoring.md cites the numbers.
2. **M12 Report:** `/report` flow: fill `~/Notes/ML/Retail-Intelligence-Platform/report.md`, publish as a Claude Doc.

## For Phát's review (kept current at every milestone close; read this first)
**Decisions made without your sign-off (D21 autonomous run):** D22 segmentation k = 4 (not 6) + production refit · D23 churn = logistic regression on window/rate features, no calibrator · D24 CLV = Tweedie LightGBM behind a ranking gate · D25 recs = buy-again (repeats) + item-CF (discovery) · D26 forecast = ARIMAX with weekday dummies, structural zeros · D27 pre-registered test protocol, risk bands = probability thirds.
**M10 (decided with you):** D29 local Docker deploy, cloud options in `docs/deploy.md` (recommend Hugging Face Spaces) · D30 keyword product categories · D31 real-model what-if simulators (`/simulate`) · D32 windows vs snapshots, units, full catalog, dark dropdowns. Frontend fixes are in a separate commit so you can keep or drop them when merging with Lovable.
**Pre-publish sweep (2026-12-04, asked by you: "fix all the bugs before push"):** Predictions page showed segment "Unknown" and £0 at high risk (client-side join across differently paged lists; rows now carry their context, band totals server-side, D34) · churn explanations told 60% of customers who bought within 7 days that recency raised their risk (collinearity across factor groups; merged "Recency & rhythm", now 16%, all slow buyers; D33) · item-CF scores shown as "1150% match" · factor bars overflowing the card · profile chart drew no orders (`<Bar>` in an `<AreaChart>`) · Monitoring's fake "Trigger Retraining" toast and invented telemetry · ~12 more labels with no data source (D34). Two regression tests added. Not bugs: the 13 TypeScript strict errors and ~119 Prettier issues already in Lovable's files (unchanged counts; none on new lines).
**Bugs found and fixed along the way:** per-customer risk explanations first blamed recency for a customer who bought 3 days ago (collinearity + drift; fixed by grouped, population-centered factors, D28) · churn tie-break picked by row order (fixed to a deterministic sort + test, D23) · `recommend()` padded short lists with excluded products (fixed + test) · pandas 3 `concat` with an empty frame turned money columns into `object` (fixed in `history_at` + tests) · cohort retention counted the 9-day Dec 2011 as a month (D16).
**M10 bugs found in your review and fixed:** customers list/profile crash (`predictedValue90D` from pydantic `to_camel`; contract test added) · KPI range tabs ignored (window endpoints) · invented model numbers shown as real (ROC-AUC "0.89" vs 0.740, CLV "MAE £41" vs £535, "Prophet + XGBoost", "95% intervals") · percent metrics 100× too small, popularity 100× too large · dropdown options invisible (no `color-scheme: dark`) · a first Docker build failed silently behind `| tail`.
**Corrections to earlier statements:** reversed orders total £424k, not £436k; the third-largest reversed line was 60 picnic baskets at £649.50 (not "12,540 units") (D14, fixed in commit 0ca3411; 5e19dbd keeps the old text).
**Test results to look at first:** `reports/system_eval.md`: all 5 pre-registered criteria pass; churn probabilities over-predict in Q4 (raw, by design D27); CLV totals 34% low in Q4; seasonal naive beat the forecast over the first week.
**Open questions for you:** UI wording "churn probability" vs "90-day inactivity risk" (53% of churners come back) · UI segment list shows 4 of its 6 names · which host (if any) to deploy to, and whether Lovable can set build-time env vars (`VITE_USE_REAL_API`) · keep or drop the frontend commit when merging with Lovable (merging the PR keeps it) · should models without drift data show "Healthy" or "Not monitored" (M11).
**Quizzes (answer any time):**
- M1: a customer buys 6 on Jan 10 and 6 on Jan 20, cancels 6 on Jan 25: which purchase is removed, and what changes with `direction="forward"`? · Why does `python ml/pipeline/clean.py` work now but failed before?
- M2: why did every cohort's last cell show 7–12% retention, and what would a churn model trained on monthly activity have learned?
- M3: a customer's only pre-06-13 purchase was placed 06-08 and cancelled 06-20: in the 06-13 snapshot? `monetary`? `churn_90d` if nothing else until December? Why is `history_days` not a model input?
- M4: silhouette was best at k = 2–3; why choose k = 4, and why does production refit on the 12-10 snapshot instead of reusing the val model?
- M5: the train-vs-val adversarial AUC was 0.999, yet val ROC-AUC was 0.76: how can both be true, and which metric suffered from the shift?
- M6: predicting £0 for everyone has a competitive MAE here. Why, and what stops it from being selected?
- M7: why does "buy again" beat collaborative filtering on all purchases but can't compete on the discovery track?
- M8: why is MAPE a bad metric for this series, and why do all models under-forecast Jul–Nov?
- M10: `api-http.ts` returns `Promise<Customer[]>` and TypeScript compiled, so why didn't it catch `predictedValue90D`, and what would catch it at runtime? · Moving recency 58 → 200 days only raised churn 29% → 34%: why (D28), and what would the slider show if `recency_ratio` were NOT recomputed? · The window cache is keyed by days only: what would it serve if M11 reloaded predictions into a running API, and the simplest fix? · `curl` got every page with 200 but the API saw no requests: where does data fetching happen, and what does that imply when frontend and API live on different domains?
- Pre-publish sweep: the API's `/predictions/recommendations` route kept `response_model=list[ProductRecommendation]` for a moment after data.py started adding `segment`: what would the client have received, and why did the contract test still matter? · Customer 14646 bought 2 days ago, yet the model's `recency_days` term pushed their risk UP: how can a sensible model have a negative recency coefficient, and why does merging it with the gap features fix the explanation without changing the prediction?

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
| 2026-12-02 | M9b batch scoring | 4,324 customers scored in 5.59 s | 13 tables + metadata + drift reference | risk Low/Medium/High = 38% / 39% / 23%; Champions = 22% of customers, 66% of predicted 90-d revenue; 30-day forecast £835k (15 closed days); grouped risk factors (D28). Tests 91. |
| 2026-12-04 | Pre-publish bug sweep (D33, D34) + README | tests 125/125 (2 new regression) | recent buyers (≤ 7 d) blamed on recency 60% → 16% | predictions byte-identical after batch rerun; High-risk lifetime spend £268k (UI showed £0); mock mode renders clean; tsc/lint: no new issues. |
| 2026-12-03 | M10 deploy (local) + dashboard fixes | tests 123/123 (contract 22 shapes, simulator parity 40/40, window invariants 30/90/180) | container p95 < 16 ms on 16/18 routes; simulator 4.9 ms; full catalog / clusters ~108 ms (819 / 371 KB) | image 836 MB, 338 MiB RAM, healthy in 6 s, non-root, no scikit-learn; categories cover 95% of revenue; cloud hosting not created (runbooks in docs/deploy.md). |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [x] M3 Feature snapshots (2026-12-01)
- [x] M4 Segmentation (2026-12-01)
- [x] M5 Churn (90d) (2026-12-02)
- [x] M6 CLV (90d) (2026-12-02)
- [x] M7 Recommendations (2026-12-02)
- [x] M8 Sales forecast (2026-12-02)
- [x] M9 System eval + batch scoring (2026-12-02)
- [x] M10 Deploy, local (2026-12-03)
- [ ] M11 Monitor (decide with Phát)
- [ ] M12 Report

## Open questions
- UI wording: the label is 90-day *inactivity* (53% of "churners" return later). Keep the UI name "churn probability" or rename to "inactivity risk"? Decide by M9 (affects `src/lib/types.ts` copy only).
- ~~The UI's `Product.category` has no source in the data.~~ Resolved: keyword rules (D30).
- Hosting: pick a provider (recommended Hugging Face Spaces, `docs/deploy.md`) and check whether Lovable supports build-time env vars.
- Quiz answers from the M1 and M2 summaries (async): log any gaps in lesson.md at the next close.
