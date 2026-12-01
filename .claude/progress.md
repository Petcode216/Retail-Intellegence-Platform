# Progress

## Now
**Milestone:** M2: Business EDA. **Step:** none in flight: M1 done 2026-12-01, waiting on Phát's review, commit OK and go for M2.
**Timebox:** none (EDA is descriptive, no tuning).

**Next steps, in order**
1. **M2 Business EDA.** Create `notebooks/03_business_eda.ipynb` reading only `data/processed/*.parquet` (never the Excel). Sections, each ending in a one-line finding with its grain and number:
   (a) revenue/orders/AOV per day, week and month + day-of-week and hour patterns (no Saturdays; Q4 surge);
   (b) customer concentration: Pareto curve of revenue by customer (share of revenue from the top 20%);
   (c) monthly acquisition cohorts → retention matrix;
   (d) inter-purchase gaps per customer (confirms D4's 90-day horizon) and churn base rate per cutoff;
   (e) basket stats: lines and £ per invoice, UK vs non-UK, guest vs identified;
   (f) product long tail: revenue share of the top 10% of products, distinct products per customer;
   (g) returns: matched vs unmatched cancellations, return rate per customer.
   Save charts to `reports/figures/eda_*.png` and write `reports/eda.md` (findings + figure links + what each implies for M3–M8).
   Run headless: `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_business_eda.ipynb`.
   Done when: the notebook runs top to bottom with no errors, every finding in `eda.md` cites its notebook section, and the implications list names which feature or model choice it affects.
2. **M3 Feature snapshots** (`ml/features/`): `build_snapshot(customer_tx, cancellations, reversed, cutoff)` → features `< T`, labels in `[T, T+90d)`; train/val/test snapshot sets per D4; leakage + shape tests. Two traps from M1:
   - **Restore straddling reversals (D14):** feature history = customer_transactions `< T` PLUS reversed_purchases with `InvoiceDate < T <= reversed_at` (243/303/237 rows at the three cutoffs). Labels use the cleaned table only.
   - **Return features use unmatched cancellations only** (`matched_purchase == False`, cancellation date `< T`). Matched ones already removed their purchase, so counting them double-counts; customer 12346's only purchase was reversed (would divide by zero).
3. **M4 Segmentation** (K-Means, D7).

## Eval score history
| Date | Step / change | Metric 1 | Metric 2 | Notes |
|---|---|---|---|---|
| 2026-12-01 | M1 pipeline hardening | tests 28/28 green | validation 0 failures | raw 541,909 rows reconcile exactly: 5,268 dup + 2,944 non-product + 8,668 cancellations + 2,492 invalid + 2,805 reversed + 519,732 clean. Clean revenue £9.82M. 2,805 reversed purchases kept aside with `reversed_at`. Cached run 1.9 s (was 31 s), peak RAM 0.59 GB. |

## Checklist
- [x] M1 Data pipeline hardening (2026-12-01)
- [ ] M2 Business EDA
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
- Delete the empty uv stub `src/retail_intellegence_platform/` now that `ml` is the installed package (D13)? Needs Phát's OK.
- `notebooks/02_data_cleaning_pipeline.ipynb` (Phát's one-cell stub reading the processed parquet): keep as is, or turn it into the pipeline-output check notebook?
- Quiz answers from the M1 summary (async): log any gaps in lesson.md at the next close.
