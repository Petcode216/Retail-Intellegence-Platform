# Retail Intelligence Platform

An end-to-end machine learning platform built on the **UCI Online Retail** dataset (541,909 transactions from a UK online retailer, Dec 2010 – Dec 2011). Raw invoices go through a validated cleaning pipeline and point-in-time feature snapshots, then into five models: customer segments, 90-day churn, 90-day customer value, product recommendations and a daily revenue forecast. A FastAPI service serves the batch predictions to a React dashboard.

Every model is compared against a simple baseline, selected on a validation snapshot, and tested **once** on a held-out quarter under a protocol written down before the test was run.

![Dashboard overview: 90-day KPIs, model-driven business signals and the revenue trend](docs/images/dashboard-overview.png)

> **Status:** milestones M1–M10 done (pipeline → models → system evaluation → local Docker deploy). Drift monitoring was descoped: the reference distributions are stored, and the dashboard marks models "Not monitored" rather than "Healthy". Details: [PROGRESS.md](PROGRESS.md).

---

## Results on the held-out test quarter

Test snapshot: cutoff **2011-09-11**, outcomes measured over the next 90 days (Sep–Dec 2011, the Q4 peak). Brackets are 95% bootstrap confidence intervals. Full report: [`reports/system_eval.md`](reports/system_eval.md).

| Model | Approach | Test result | Baseline |
|---|---|---|---|
| **Churn** (no purchase in the next 90 days) | Logistic regression on 18 window/rate features | ROC-AUC **0.740** [0.724, 0.757]; 0.740 on recently active customers | Recency only: 0.684; 0.603 on recently active |
| **Customer value** (revenue in the next 90 days) | LightGBM, Tweedie loss | Spearman **0.522**, MAE **£535** | Trailing 90-day spend: 0.446, £586 |
| **Recommendations: buy again** | Customer's own repeat history | NDCG@10 **0.381**, hit rate 83% | Popularity: 0.113 |
| **Recommendations: discovery** (new-to-customer products) | Item-item collaborative filtering (20 neighbors) | NDCG@10 **0.106** | Popularity: 0.055 |
| **Revenue forecast** (30 days, daily) | ARIMAX(1,1,1) on log revenue + weekday dummies | WAPE **17.9%** | Seasonal naive: 25.6% |
| **Segments** | K-Means, k = 4 (Champions, At Risk, New, Lost) | Segment alone ranks churn at AUC 0.700 | Pass mark set in advance: > 0.6 |

All five pass criteria set before the test (D27) were met. What the test also showed:

- **Churn probabilities run high in Q4:** 0.52 predicted vs 0.43 observed. The probabilities ship uncalibrated, so read them as a ranking.
- **Customer-value totals come out 34% low in Q4:** the training windows never saw a holiday surge.
- **The seasonal-naive forecast beat the model over the first week;** the model wins over 30 days.
- **"Churn" here means 90 days without a purchase, not a final exit:** 53% of churned customers buy again later.

## Dashboard

The dashboard is a React app (TanStack Start, scaffolded with Lovable). By default it shows mock data; it switches to the FastAPI backend when built with `VITE_USE_REAL_API=true`.

<table>
<tr>
<td width="50%"><img src="docs/images/dashboard-predictions.png" alt="What-if simulator re-scoring a customer with the production churn model, next to the churn score distribution"><br><sub><b>Predictions.</b> What-if simulator: move an input and the production logistic regression re-scores the customer (<code>/simulate</code>).</sub></td>
<td width="50%"><img src="docs/images/dashboard-sales.png" alt="30-day revenue forecast with an 80% prediction interval after 45 days of history"><br><sub><b>Sales &amp; Forecast.</b> 30-day ARIMAX forecast with 80% intervals; the store's Christmas closure is modeled as zero-revenue days.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/dashboard-customers.png" alt="Customer directory with segment, recency, lifetime spend, churn probability and predicted 90-day value"><br><sub><b>Customers.</b> Customer directory, highest predicted 90-day value first (200 per page; filter by segment, risk and country): segment, churn probability and predicted 90-day value.</sub></td>
</tr>
</table>

## Model highlights

**Segments.** Four behavioral clusters, shown on the first two principal components (validation snapshot 2011-06-13). In the 2011-12-10 production refit, Champions are 22% of customers and carry 66% of predicted 90-day revenue.

![Customer segments on the first two principal components](reports/figures/seg_map.png)

**Churn model selection.** On validation, logistic regression matches LightGBM and clearly beats recency alone, so the simpler, explainable model won (D23).

![Validation ROC-AUC of churn candidates versus majority and recency-only baselines](reports/figures/churn_leaderboard.png)

**Forecast on the Q4 holdout.** 30 days from 2011-11-09: the model (blue) tracks the weekly pattern; the 80% band covered 92% of days.

![Daily revenue forecast vs actual and seasonal naive, 30 days from 2011-11-09](reports/figures/se_forecast_holdout.png)

## How it works

```mermaid
flowchart LR
    A[Online Retail.xlsx<br/>541,909 rows] --> B[ml.pipeline.clean<br/>dedupe, pair cancellations,<br/>validate]
    B --> C[ml.features.snapshot<br/>26 features x 10 cutoffs,<br/>90-day labels]
    C --> D[Train + select on val<br/>segmentation, churn, CLV,<br/>recs, forecast<br/>MLflow tracking]
    D --> E[ml.evaluation.system_eval<br/>test quarter, run once]
    D --> F[ml.scoring.batch<br/>refit + score 4,324 customers]
    F --> G[(data/predictions<br/>parquet + metadata)]
    G --> H[FastAPI<br/>/api/v1, Docker]
    H --> I[React dashboard]
```

Design choices that matter (full log with reasons: [`.claude/decisions.md`](.claude/decisions.md)):

- **Point-in-time snapshots.** For a cutoff T, features use only invoices before T, and labels come from `[T, T + 90 days)`. Tests check that nothing after T leaks in. The training rows for an evaluation cutoff E all satisfy T + 90 days ≤ E.
- **Every row accounted for.** Cleaning reconciles all 541,909 raw rows into duplicates, non-product codes, cancellations, invalid rows, reversed purchases and **519,732 clean sales** (£9.82M).
- **Baselines first, test once.** Each model is selected on validation against a simple baseline. The test protocol (metrics, slices, pass criteria) was written down before the test was computed (D27).
- **Batch scoring + a thin API.** Predictions are computed offline and served from parquet. The what-if simulators call the real production models. The container needs no scikit-learn; p95 latency is under 16 ms on 16 of 18 routes.
- **Explanations.** Each customer's churn risk is split into factor groups, measured against the average customer. A feature derived from others shares their group (`recency_ratio` = recency ÷ usual gap), so collinear coefficients cancel and a customer who bought 2 days ago is not told that recency raises their risk (D28, D33).

## Quick start

Requires Python 3.12 + [uv](https://docs.astral.sh/uv/), and Node or Bun for the dashboard.

```bash
git clone https://github.com/Petcode216/Retail-Intellegence-Platform.git
cd Retail-Intellegence-Platform
uv sync

# 1. Data: download "Online Retail.xlsx" from https://doi.org/10.24432/C5BW33 into data/raw/
uv run python -m ml.pipeline.clean            # raw Excel -> data/processed/*.parquet
uv run python -m ml.features.snapshot         # -> data/features/snapshots.parquet

# 2. Models (selection on the validation snapshot; reports + figures in reports/)
uv run python -m ml.segmentation.train
uv run python -m ml.churn.train
uv run python -m ml.clv.train
uv run python -m ml.recommendation.train
uv run python -m ml.forecasting.train
uv run python -m ml.evaluation.system_eval    # held-out test quarter (reproduces reports/system_eval.md)

# 3. Production refit + batch predictions for the API
uv run python -m ml.scoring.batch             # -> data/predictions/

# 4. Serve
uv run uvicorn backend.app.main:app --port 8000          # API docs at http://localhost:8000/docs
npm install                                               # or: bun install
VITE_USE_REAL_API=true VITE_API_BASE_URL=http://localhost:8000/api/v1 npm run dev -- --port 8080

uv run pytest                                  # 123 tests: pipeline, leakage, models, API contract
```

Docker (API only, serves the `data/predictions/` folder): `docker compose up --build` → http://localhost:8000/docs. Cloud hosting options and runbooks: [`docs/deploy.md`](docs/deploy.md). Experiments: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Repository layout

```text
ml/
  pipeline/        ingest (Excel -> parquet cache), clean, validate, product categories
  features/        point-in-time customer snapshots + labels
  segmentation/ churn/ clv/ recommendation/ forecasting/   train + select, one package per model
  evaluation/      one-time system evaluation on the test quarter
  scoring/         production refit + batch predictions, explanations, model cards
  config.py        dates, horizon, paths (single source of truth)
backend/app/       FastAPI: main.py (routes), data.py (prediction store), schemas.py (API contract)
src/               React dashboard (routes/, lib/api.ts + types.ts mirror the API contract)
notebooks/         01 data understanding · 02 pipeline output check · 03 business EDA
reports/           per-model reports, metrics JSON, figures
tests/             pytest suite
docs/              deploy runbook, README images
```

## Tech stack

**ML:** Python 3.12, pandas, NumPy, scikit-learn, LightGBM, statsmodels, MLflow · **Serving:** FastAPI, Pydantic, Docker · **Frontend:** React, TypeScript, TanStack Start, Recharts, Tailwind (scaffolded with Lovable) · **Tooling:** uv, pytest, Jupyter

## Dataset

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

The raw file is not included in this repository; download it to `data/raw/` to reproduce the results. All generated data (`data/interim`, `data/processed`, `data/features`, `data/predictions`) is rebuilt by the commands above.

## License

Educational and portfolio project. The dataset is provided by the UCI Machine Learning Repository under its own terms.
