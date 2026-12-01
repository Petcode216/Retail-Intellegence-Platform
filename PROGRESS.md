# Retail Intelligence Platform — Roadmap

**Status:** 🚧 In development · **Last updated:** 2026-12-01 · **Branch:** `ml-platform`

Public summary of where the project stands. Detailed working state lives in `.claude/progress.md`, design reasons in `.claude/decisions.md`.

| # | Milestone | Status | Result |
|---|---|---|---|
| — | Product & system design, environment setup | ✅ | README, `uv` project, folder layout, notebook 01 (data understanding) |
| M1 | Data pipeline hardening | ✅ 2026-12-01 | `python -m ml.pipeline.clean`: 541,909 raw rows → 519,732 clean sales (every row accounted for); 28 tests |
| M2 | Business EDA | ⏭ next | Trends, cohorts, Pareto, purchase gaps, baskets |
| M3 | Feature snapshots (point-in-time, 90-day labels) | | |
| M4 | Customer segmentation (K-Means) | | |
| M5 | Churn prediction (90 days) | | |
| M6 | Customer lifetime value (90 days) | | |
| M7 | Product recommendations | | |
| M8 | Sales forecasting (7 / 30 days) | | |
| M9 | System evaluation + batch scoring | | |
| M10 | Deploy | | Approach decided after M9 |
| M11 | Monitoring | | Approach decided after M9 |
| M12 | Final report | | |

## Reproduce
```bash
uv sync                                   # installs deps + the `ml` package (editable)
# download the UCI Online Retail dataset to data/raw/Online Retail.xlsx
uv run python -m ml.pipeline.clean        # raw Excel -> data/processed/*.parquet
uv run pytest                             # unit + data-contract tests
```
