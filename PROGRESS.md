# Retail Intelligence Platform — Roadmap

**Status:** ✅ Built (M1–M10); monitoring descoped · **Last updated:** 2026-12-04 · **Branch:** `ml-platform`

Public summary of where the project stands. Detailed working state lives in `.claude/progress.md`, design reasons in `.claude/decisions.md`.

| # | Milestone | Status | Result |
|---|---|---|---|
| — | Product & system design, environment setup | ✅ | README, `uv` project, folder layout, notebook 01 (data understanding) |
| M1 | Data pipeline hardening | ✅ 2026-12-01 | `python -m ml.pipeline.clean`: 541,909 raw rows → 519,732 clean sales (every row accounted for); 28 tests |
| M2 | Business EDA | ✅ 2026-12-01 | [`reports/eda.md`](reports/eda.md): Q4 surge (Nov = 2.2× normal), top 20% customers = 74% of revenue, 86% of repeat gaps ≤ 90 days |
| M3 | Feature snapshots (point-in-time, 90-day labels) | ✅ 2026-12-01 | `python -m ml.features.snapshot`: 26 features × 10 cutoffs (25,982 rows), leakage-tested |
| M4 | Customer segmentation (K-Means) | ✅ 2026-12-01 | [`reports/segmentation.md`](reports/segmentation.md): 4 segments, next-90-day churn 20% (Champions) → 75% (Lost) |
| M5 | Churn prediction (90 days) | ✅ 2026-12-02 | [`reports/churn.md`](reports/churn.md): val ROC-AUC 0.76 vs 0.67 recency-only (logistic regression) |
| M6 | Customer lifetime value (90 days) | ✅ 2026-12-02 | [`reports/clv.md`](reports/clv.md): Tweedie LightGBM; ranks customers clearly better than trailing spend (Spearman 0.53 vs 0.47) |
| M7 | Product recommendations | ✅ 2026-12-02 | [`reports/recommendation.md`](reports/recommendation.md): buy-again hits 88% of customers; item-CF doubles popularity for discovery |
| M8 | Sales forecasting (7 / 30 days) | ✅ 2026-12-02 | [`reports/forecasting.md`](reports/forecasting.md): ARIMAX, daily WAPE 32% vs 41% seasonal naive |
| M9 | System evaluation + batch scoring | ✅ 2026-12-02 | [`reports/system_eval.md`](reports/system_eval.md): all 5 pre-registered test criteria pass; `python -m ml.scoring.batch` scores 4,324 customers in ~6 s |
| M10 | Deploy (local) | ✅ 2026-12-03 | FastAPI + Docker serving batch predictions to the dashboard; p95 < 16 ms on 16/18 routes; real-model what-if simulators; cloud runbooks in [`docs/deploy.md`](docs/deploy.md) |
| M11 | Monitoring | descoped | Not built. Drift reference stored (`drift_reference.json`), latency at `/api/v1/ops/metrics`; the dashboard shows models as "Not monitored" |
| M12 | Final report | ⏭ next | |

## Reproduce
```bash
uv sync                                   # installs deps + the `ml` package (editable)
# download the UCI Online Retail dataset to data/raw/Online Retail.xlsx
uv run python -m ml.pipeline.clean        # raw Excel -> data/processed/*.parquet
uv run pytest                             # unit + data-contract tests
```
