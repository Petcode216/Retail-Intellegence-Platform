# Retail Intelligence Platform

End-to-end ML platform on the UCI Online Retail dataset (segments, churn, CLV, recommendations, sales forecast) feeding a Lovable-built React dashboard; a portfolio project for Phát.

Type: ML · Notes: ~/Notes/ML/Retail-Intelligence-Platform/ (lesson.md + report.md: write-only, never auto-load)

## Project docs (in this folder)
- `progress.md`: current step, next steps, eval history. Imported below; updated by `/close-step`.
- `plan.md`: milestones and scope. Read it when choosing the next step or when a request might be out of scope.
- `decisions.md`: why things are the way they are. Read it before changing a design choice; append when making one.

## Commands
- Pipeline (raw Excel -> cleaned parquet): `uv run python -m ml.pipeline.clean`
- Feature snapshots (cleaned parquet -> data/features/snapshots.parquet): `uv run python -m ml.features.snapshot`
- Segmentation (snapshots -> segments.parquet, MLflow `segmentation`): `uv run python -m ml.segmentation.train`
- Churn selection (val): `uv run python -m ml.churn.train` -> reports/churn_metrics.json (`selected` config is reused by M6/M9)
- CLV selection (val): `uv run python -m ml.clv.train` -> reports/clv_metrics.json
- Recommendations (val): `uv run python -m ml.recommendation.train` -> reports/recommendation_metrics.json
- Forecast backtest: `uv run python -m ml.forecasting.train` -> reports/forecasting_metrics.json
- System eval on TEST (pre-registered D27; rerun only to reproduce): `uv run python -m ml.evaluation.system_eval`
- Batch scoring (production refit + predictions for the API): `uv run python -m ml.scoring.batch` -> data/predictions/
- MLflow UI: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` (store + `mlruns/` gitignored; configured in `ml/tracking.py`)
- API (dev): `uv run --group api uvicorn backend.app.main:app --port 8001` (port 8000 is taken by another local container); docs at /docs, latency at /api/v1/ops/metrics
- Dashboard on the real API: `VITE_USE_REAL_API=true VITE_API_BASE_URL=http://localhost:8001/api/v1 node_modules/.bin/vite dev --port 8080` (without the flag it shows mock data)
- Docker: `API_PORT=8002 docker compose up --build`; cloud options + runbooks in `docs/deploy.md` (nothing created)
- Tests: `uv run pytest`
- Run a notebook headless (saves outputs in place): `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`
- Eval: per model, added from M5 on.

## Environment
- WSL2, 4.8 GB RAM (swap often full), 16 CPU threads, RTX 3050 4 GB (not needed: tree models on CPU). Keep memory low: load parquet, not Excel.
- Raw data `data/raw/Online Retail.xlsx` (UCI, doi 10.24432/C5BW33) is gitignored; download it there to reproduce. Excel read takes ~25 s, so ingest caches `data/interim/raw.parquet`.
- Dashboard debugging: browser `console.error` output (crash stacks) is forwarded to the Vite dev-server log by Lovable's error capture; headless check with Windows Edge `--headless=new --virtual-time-budget=15000 --dump-dom <url>`.
- API changes after a batch rerun or code edit need an API restart (no --reload in the background server).
- pandas 3.x: `astype(str)` keeps NaN as NaN (not the string "nan"); string columns use the `str` dtype; copy-on-write is on.
- Lovable syncs `main`. ML work lives on branch `ml-platform` (D3). The tree holds uncommitted Lovable frontend files: stage explicit paths only, never `git add -A`.

## Conventions
- Time cutoffs: history = `InvoiceDate < T`; label window = `T <= InvoiceDate < T + 90 days` (D4).
- The test snapshot (cutoff 2011-09-11) is touched once, in M9.
- Dates, horizon and paths come from `ml/config.py` only; training rows for an evaluation cutoff E come from `training_cutoffs(E)` (T + 90 d <= E). Exception: `notebooks/03_business_eda.ipynb` keeps its own date constants as a frozen M2 record.
- Generated data goes to `data/interim` (cache) or `data/processed` (clean tables) or `data/features` (model inputs); raw is never modified.
- API ↔ UI contract: any response shape change updates `src/lib/types.ts` and `backend/app/schemas.py` together (`tests/test_api.py` contract test fails otherwise); units follow the mock (percent metrics in percent units, shares 0–1).
- Analysis numbers go through `note()` into a JSON file (`reports/eda_findings.json`); markdown reports cite only those (D17). Charts: reference data-viz palette (one color per single series, grey for context, no dual axes), saved to `reports/figures/`.

## Workflow
- One step at a time via `/step` → `/close-step`, tied to a milestone in `plan.md`. Tuning against evals is timeboxed (stated in `progress.md`).
- **Override of `~/.claude/workflow/guided-coding.md` (D1):** Claude writes all code, core logic included, heavily commented. Phát reviews each step's code and files. Still required: scope + file map stated before building, one quiz per step placed in the end-of-step summary (answered async), `lesson.md` and build log at close, commit only on Phát's yes.
- Since 2026-12-01 (D21): run milestones back to back without pausing; close each with the close-step docs and one commit on `ml-platform`. Never push, never create cloud resources; Phát reviews afterwards.

@progress.md
