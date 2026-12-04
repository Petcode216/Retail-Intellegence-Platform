# Plan: Retail Intelligence Platform

Source of truth for scope and milestones. Status lives in `progress.md`, reasons in `decisions.md`.

## Goal
Turn one year of raw e-commerce transactions into decisions a retailer can act on: who to retain (churn), who is worth investing in (CLV), how customers group (segments), what to offer them (recommendations), and how much revenue to expect (forecast). The measurable value is each model beating its trivial baseline on a time-based holdout it never saw; the portfolio value is a reproducible, tested, deployable ML system.

## What it is
- A Python package `ml/` that cleans the UCI Online Retail data, builds point-in-time customer snapshots, and trains/evaluates five models.
- Each model logs runs to MLflow and writes batch predictions for the latest cutoff (2011-12-10).
- The Lovable React dashboard (`src/`) already defines the output contract in `src/lib/types.ts`; the backend (deploy milestone) will serve these predictions to it.

## Architecture (target)
```
data/raw/Online Retail.xlsx
   │  ml/pipeline/ingest.py   (str dtypes, parquet cache)
   ▼
data/interim/raw.parquet
   │  ml/pipeline/clean.py + validate.py (dedupe, non-product, cancellations)
   ▼
data/processed/{transactions_cleaned, customer_transactions, cancellations, products}.parquet
   │  ml/features/  (snapshot at cutoff T: features < T, labels in [T, T+90d))
   ▼
data/features/snapshots.parquet ─────────────┬──────────────┬─────────────┐
   │                                          │              │             │
   ▼                                          ▼              ▼             ▼
ml/segmentation   ml/churn   ml/clv    ml/recommendation   ml/forecasting (daily revenue)
   │                 │          │              │                  │
   └─────────────── MLflow runs (mlruns/) + batch predictions ────┘
                                   │
                                   ▼
                 Deploy (M10, options decided together) ──► React dashboard (src/)
```

## Stack
Python 3.12 + uv; pandas 3, numpy, scikit-learn, LightGBM, statsmodels; MLflow local tracking (D10); pytest; Jupyter for EDA. Frontend: TanStack Start + React (Lovable). Deploy/monitor stack: open (M10, M11).

## Milestones
Each milestone is split into steps in `progress.md`. Every milestone states its eval.
1. **M1 Data pipeline hardening**: string dtypes on ingest + parquet cache; remove exact duplicates; full non-product code audit; pair exact cancellations with their purchases; product master table; validation checks; unit tests; rerun notebook 01. Eval: tests green, validation checks pass, row counts reconcile raw → clean.
2. **M2 Business EDA**: revenue trends and seasonality, customer concentration (Pareto), cohort retention, inter-purchase gaps (confirms the 90-day horizon), basket stats, product long tail, country mix. Notebook + `reports/eda.md` with charts. Eval: every finding states grain, number, source cell.
3. **M3 Feature snapshots**: `build_snapshot(tx, cutoff)` → per-customer features (RFM, tenure, AOV, diversity, gaps, trend, return rate, country) + labels (churn, 90-day revenue); train/val/test snapshot sets (D4). Eval: leakage tests (features use only `< T`), shape/dtype tests, label base rates per split.
4. **M4 Segmentation**: K-Means on scaled behavioral features, k by silhouette + bootstrap stability, clusters named from profiles (D7), 2D projection for the UI. Eval: silhouette, Davies-Bouldin, ARI stability, separation of next-90-day churn/revenue across segments.
5. **M5 Churn (90d)**: majority + recency-only baselines → logistic regression → LightGBM; probability calibration. Eval (val snapshot): ROC-AUC, PR-AUC, Brier vs baseline (D5).
6. **M6 CLV (90d revenue)**: trailing-spend baseline → LightGBM Tweedie → hurdle (P(active) × E[spend | active]). Eval (val): MAE, RMSE, Spearman, top-decile revenue capture (D6).
7. **M7 Recommendations**: popularity baseline → item-item collaborative filtering; bought-together pairs (support/lift) for product pages. Eval (val window): precision@10, recall@10, NDCG@10, catalog coverage (D8).
8. **M8 Sales forecast**: daily revenue on a 6-day trading week; seasonal-naive / moving-average baselines → ETS/SARIMA → LightGBM with lags + calendar; 7- and 30-day horizons with intervals. Eval: rolling-origin backtest MAE/RMSE, interval coverage (D9).
9. **System eval (M9)**: one final test-snapshot evaluation per model with bootstrap CIs; error analysis by slice (UK vs non-UK, new vs returning, frequency bands); calibration on test; batch scoring at cutoff 2011-12-10 → prediction tables matching `src/lib/types.ts`.
10. **Deploy (M10)**: decision point with Phát. Options to compare then: FastAPI serving precomputed predictions + on-demand endpoints in Docker (Railway / Render / Fly.io); predictions in PostgreSQL/Supabase; wire `src/lib/api.ts` to the API.
11. **Monitor (M11)**: decision point with Phát. Options: input drift (PSI per feature, as the UI expects), prediction-distribution drift, MLflow model registry/versions, latency logging, label-arrival feedback and retraining trigger. **Descoped at wrap-up (D36):** only the drift reference and the latency endpoint exist; models show "Not monitored".
12. **Report (M12)**: `/report` writes the end-to-end report.

## Verification
- `uv run pytest` green.
- `uv run python -m ml.pipeline.clean` rebuilds `data/processed/` from raw with validation passing.
- From M5 on: each model's eval command reproduces the scores in `progress.md`.
- M9: one command rebuilds features, retrains final models, and writes batch predictions.
