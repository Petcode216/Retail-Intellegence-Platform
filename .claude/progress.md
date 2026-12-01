# Progress

## Now
**Milestone:** M3: Feature snapshots. **Step:** none in flight: M2 done 2026-12-01, waiting on Phát's review, commit OK and go for M3.
**Timebox:** none (M3 builds data, no tuning).

**Next steps, in order**
1. **M3 Feature snapshots** (`ml/features/`). Build `build_snapshot(customer_tx, cancellations, reversed, cutoff, horizon_days=90)` → one row per customer with ≥1 purchase before T: features from history `< T`, labels from `[T, T+90d)`.
   - **History (D14):** customer_transactions `< T` PLUS reversed_purchases with `InvoiceDate < T <= reversed_at` (243/303/237 rows at the three cutoffs). Labels use the cleaned table only.
   - **Features (from reports/eda.md "What this means"):** recency days, frequency (distinct purchase days), monetary (and log), AOV, lines per order, distinct products, tenure days, mean/std/median of own gaps, recency ÷ own median gap, spend last 90 d vs prior 90 d, market (UK/export), `first_seen_in_first_month` (tenure left-censored), `has_returned` + return rate clipped at 1 from **unmatched** cancellations `< T` (matched ones already removed their purchase; customer 12346 would divide by zero).
   - **Undefined features (36% are one-time buyers; early cutoffs have short history):** gap mean/median/std and recency ÷ median gap don't exist with < 1–2 gaps, and "prior 90 days" doesn't exist when history < 180 d. Rule: fill with a documented sentinel (e.g. gap stats = recency-based fallback or 0) AND add indicator columns `n_gaps`, `is_one_time_buyer`, `history_days` (days from data start to T) so the model can tell "missing" from "zero"; compute spend trend over the history available and record the choice in decisions.md. Tree models (LightGBM) could take NaN natively, but logistic regression and K-Means cannot, so the snapshot stores filled values + indicators.
   - **Labels:** `churn_90d` (no purchase in window), `revenue_90d` (sum TotalPrice in window).
   - **Splits (D4):** train snapshots at cutoffs ≤ 2011-03-15 (decide spacing, e.g. monthly from 2011-01-14, and record it), val 2011-06-13, test 2011-09-11, scoring 2011-12-10 (features only). Save to `data/features/snapshots.parquet` with a `cutoff` and `split` column.
   - **Shared constants:** create `ml/config.py` with `DATA_START`, `DATA_END` (2011-12-10, exclusive), `HORIZON_DAYS = 90`, the D4 cutoffs and processed/feature paths. They are currently duplicated in D4, CLAUDE.md and notebook 03; every model step needs them.
   - **Tests:** leakage (a purchase at/after T never changes features; one at T-1 does), restore of straddling reversals, label window bounds `[T, T+90d)`, return-rate clipping, one-time buyer gets sentinel + indicator, no NaN after fills, one row per (customer, cutoff).
   - **Step eval:** tests green; base rates per split vs EDA section D (expect ≈0.44 / 0.52 / 0.43, small shifts from restored reversals); feature summary table per split.
2. **M4 Segmentation** (K-Means, D7): fit scaler + K-Means and evaluate on the **val** snapshot (2011-06-13), because plan.md's eval (separation of next-90-day churn/revenue) needs labels; then apply the fitted scaler + model to the scoring snapshot (2011-12-10) for the UI. Test snapshot stays untouched until M9.
3. **M5 Churn** (D5).

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |
| 2026-12-01 | M2 business EDA | notebook 03 runs clean (6.5 s) | 69 findings → `reports/eda_findings.json` | 90-day horizon confirmed (86% of gaps ≤ 90 d). Churn base rate 0.443 / 0.524 / 0.430 at train/val/test cutoffs. Top 20% customers = 74% revenue. Notebook 02 = pipeline output check (validation 0 failures on disk). |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [x] M2 Business EDA (2026-12-01)
- [ ] M3 Feature snapshots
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
