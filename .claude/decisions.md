# Decisions

One entry per design choice: what, why, what was rejected. Newest at the bottom. Append when making a choice; edit an entry only to mark it superseded.

### D1. Delegated coding mode for this project (2026-12-01)
Claude writes all code including core logic, heavily commented; Phát reviews each step and approves commits. Why: Phát asked for it while working from a phone ("you finish this project your own… I will review code and files each step"). Kept from the normal ritual: scope + file map before building, one quiz per step (in the end-of-step summary, answered async), lesson.md + build log, commit only on yes, pause after each step. Rejected: guided-coding `TODO(you)` skeletons, which need a keyboard session. Overrides `~/.claude/workflow/guided-coding.md` for this repo only.

### D2. Project type ML; notes at ~/Notes/ML/Retail-Intelligence-Platform/ (2026-12-01)
The core deliverables are trained and evaluated models (churn, CLV, segmentation, recommendations, forecast). EDA (DA) and the pipeline (DE) are milestones inside it, not the project type.

### D3. Git: branch `ml-platform`, explicit staging, data not committed (2026-12-01)
Lovable syncs `main`; ML work on `ml-platform` keeps the Lovable editor untouched until the backend is ready to plug in. Only paths created in a step are staged (the tree holds uncommitted Lovable frontend edits that are not this work). Raw xlsx (23 MB, public dataset) and all generated parquet/MLflow files are gitignored; reproducible from code. Rejected: committing on `main` (every push appears in Lovable).

### D4. Time-based snapshot splits with a 90-day horizon (2026-12-01)
A snapshot at cutoff T has features from `InvoiceDate < T` and labels from `[T, T+90d)`. Cutoffs: train ≤ 2011-03-15, validation 2011-06-13, test 2011-09-11, so the test window ends exactly at the data end (2011-12-10 00:00) and no window ever reaches past a later split's cutoff. Final model for the test run is refit on cutoffs ≤ 2011-06-13; the production model is refit on ≤ 2011-09-11 and scores T = 2011-12-10. Why 90 days: median repeat-purchase gap is 28 days, p80 70, p90 110 (probe on 2011 data), so 90 days covers most normal gaps, and the UI already shows `predictedValue90d`. Rejected: random split (customers' future would leak into training), 60-day horizon (more snapshots but flags ~20% of normal buyers as churned).
Known risk: the test window is the Sep–Dec holiday ramp (monthly revenue roughly doubles), so base rates and scale shift vs train/val.

### D5. Churn: label, metrics, baseline (2026-12-01)
Churn = customer with ≥1 purchase before T and none in `[T, T+90d)`. Base rate 0.44 / 0.52 / 0.43 at the three cutoffs, so classes are balanced. Metrics: ROC-AUC (ranking for a retention list), PR-AUC, Brier score (calibration, since the UI shows probabilities). Baselines: majority class and recency-only ranking (a strong one in retail). Rejected: accuracy (hides ranking quality), a single tuned threshold carried from val to test (base rate shifts).

### D6. CLV: target, metrics, baseline (2026-12-01)
Target = customer revenue in `[T, T+90d)` (≈45% zeros, heavy tail; p99 ≈ £6–9k). Metrics: MAE (£), RMSE, Spearman rank correlation, top-decile revenue capture. Baseline: trailing 90-day spend carried forward. Models: LightGBM with Tweedie loss (made for zero-inflated, positive, skewed targets) and a hurdle model reusing churn. Rejected: plain MSE regression on raw revenue (dominated by a few outliers); BG/NBD via `lifetimes` (unmaintained, breaks on numpy 2 / pandas 3).

### D7. Segmentation: K-Means, clusters named from their profiles (2026-12-01)
K-Means on log-scaled, standardized behavioral features; k chosen by silhouette + bootstrap stability; each cluster named from its centroid profile using the UI's vocabulary (Champions, Loyal, Potential Loyalists, New, At Risk, Lost). If k ≠ 6 the UI's `SegmentName` list is adjusted. Phát chose this over rule-based RFM quintile scoring (exactly 6 names, but no learning).

### D8. Recommendations: evaluation (2026-12-01)
Train on interactions before T, test on products each customer buys in `[T, T+90d)`. Metrics: precision@10, recall@10, NDCG@10, catalog coverage; reported for all items and for new-to-customer items (wholesale buyers repurchase a lot). Baseline: global popularity in the 90 days before T.

### D9. Forecast: series, backtest, models (2026-12-01)
Daily revenue on the 6-day trading week (no Saturday trading in the data; 305 trading days). Rolling-origin backtest; MAE and RMSE primary (MAPE is unstable on low days). Baselines: seasonal naive (same weekday last week), moving average. Candidates: ETS/SARIMA, LightGBM with lag + calendar features. Intervals from backtest residual quantiles or the model's own. Rejected: LSTM/Transformer (305 points, 4.8 GB RAM). Known risk: no prior-year November, so the Q4 surge will be under-forecast.

### D10. Experiment tracking: MLflow, local (2026-12-01)
Every training run logs params, data version (hash of the cleaned parquet), and metrics to a local MLflow store (gitignored). Why: standard tool, already in the README, and its run/version history feeds the monitoring page later. Rejected: hand-rolled JSON run log (no UI, no model registry).

### D11. Root PROGRESS.md stays as a public roadmap (2026-12-01)
`.claude/progress.md` is the working state; root `PROGRESS.md` becomes a short public roadmap linked from the README, refreshed when a milestone closes.

### D12. Deploy and Monitor are open decisions (2026-12-01)
Phát decides the deploy target and monitoring approach after models are tested (M9). Options are listed in `plan.md` M10–M11; nothing is pre-built for them.

### D13. `ml/` is the installed Python package (uv_build module-root = "") (2026-12-01)
`[tool.uv.build-backend] module-name = "ml", module-root = ""` makes `uv sync` install `ml` in editable mode (a `.pth` file adds the repo root to `sys.path`), so `import ml...` works from tests, notebooks, `python -m` and even `python ml/pipeline/clean.py`. Why: `src/` belongs to the React frontend, so the default `src/<package>/` layout would mix Python and TypeScript. Rejected: pytest `pythonpath = ["."]` plus `sys.path` hacks in notebooks (works only where configured). The uv stub `src/retail_intellegence_platform/` is now unused (deletion pending Phát's OK); its `[project.scripts]` entry was removed.

### D14. Remove purchases that a cancellation exactly reverses (2026-12-01)
A cancellation of −Q units of product P by customer C is paired (via `merge_asof`, backward in time, one-to-one) with C's most recent earlier purchase of +Q units of P; that purchase is dropped from sales and the cancellation is flagged `matched_purchase`. 2,805 pairs, £424k (≈4% of revenue), including the three largest lines in the data, each cancelled 11–16 minutes later: 80,995 paper birdies (£168k), 74,215 storage jars (£77k), and 60 picnic baskets at £649.50 (£39k). (Corrected 2026-12-01: an earlier draft said £436k, measured before non-product/invalid filtering, and misquoted the third line.) Why: these orders never happened; keeping them corrupts monetary features, CLV labels and daily revenue spikes. Rejected: netting all cancellations against revenue (5.9k unmatched cancellations are partial returns, guest returns, or returns of pre-Dec-2010 purchases, so netting would mis-date and mis-attribute them); ignoring cancellations (keeps the fake £168k order). Unmatched cancellations stay in `cancellations.parquet` for return-rate features.
Point-in-time caveat (measured): purchase→cancellation lag median 9 days, p90 70 days, so 243 / 303 / 237 reversed purchases (£24.6k / £9.9k / £6.2k) straddle the 2011-03-15 / 06-13 / 09-11 cutoffs (placed before T, undone after). A snapshot must still see them, so the removed lines are saved to `reversed_purchases.parquet` with `reversed_at`; M3 adds back rows with `InvoiceDate < T <= reversed_at` to the feature history.

### D15. Cleaning rules: explicit non-product list + validity by price/quantity, not keywords (2026-12-01)
Non-product = {POST, DOT, C2, M, D, S, B, BANK CHARGES, AMAZONFEE, CRUK, PADS} or prefix `GIFT_`, from auditing every code outside the `\d{5}[A-Z]*` pattern; DCGS* codes are real products and are kept. Invalid = Quantity ≤ 0, UnitPrice ≤ 0 or missing Description. Why: the old keyword filter ("CHECK", "DAMAGED"...) is unnecessary (all such adjustments have price 0) and harmful ("BROWN CHECK CAT DOORSTOP" is a real product with 137 sales lines); and under pandas 3 its "NAN" string never matched, so missing descriptions slipped through. Product names: mode of the descriptions per StockCode (645 codes have variants).

### D16. Partial periods are excluded from period statistics and training targets (2026-12-01)
The data stops 2011-12-09 at 12:50, so Dec 2011 holds 9 days. Counting it made every cohort's last month look like a retention collapse (0.07–0.12 instead of ~0.25). Rule: period aggregates (monthly cohorts, monthly revenue comparisons) use full periods only, partial ones are shown muted or dropped; M8 drops the partial day 2011-12-09 from daily training targets. Customer snapshots are unaffected (their windows are defined by cutoffs, D4).

### D17. EDA numbers have one source: `reports/eda_findings.json` (2026-12-01)
Every headline number in notebook 03 goes through `note()` into `reports/eda_findings.json`; `reports/eda.md` cites only those, by notebook section. Why: the report can be checked against code (DA checklist "every number traces to code") and rerunning the notebook refreshes the numbers. Rejected: hand-copied numbers in markdown only (drift silently). Exception to D3: `reports/` artifacts (findings JSON, PNG figures, ~1 MB) ARE committed on purpose, because they are small and the committed report cites them; data under `data/` stays ignored.

### D18. Snapshot cutoffs on a 30-day grid; training cutoffs by the rolling-origin rule (2026-12-01)
Cutoffs every 30 days from 2011-01-14 to 2011-09-11 (9 snapshots) plus the scoring snapshot 2011-12-10, all in `ml/config.py`. The grid lands exactly on val (06-13) and test (09-11) because they are 90 = 3×30 days apart. For an evaluation cutoff E, training uses cutoffs with T + 90 d ≤ E (`training_cutoffs`): val ← {01-14, 02-13, 03-15}; test ← 01-14…06-13; production ← 01-14…09-11. Cutoffs 04-14, 05-14, 07-13, 08-12 are `refit`: they only join training for later evaluations, since their label windows overlap the val/test cutoff. Why: more training rows (1,054 + 1,452 + 1,873 for selection) without leaking labels; the first cutoff keeps 44 days of history. Rejected: a single train snapshot (1,873 rows); weekly spacing (many near-duplicate rows of the same customers).

### D19. Undefined features are filled and flagged, never left NaN (2026-12-01)
One-time buyers (71% of customers at the first cutoff, 36% at scoring) have no purchase gaps, and gap std needs ≥ 2 gaps. Fill: gap_mean/gap_median ← median gap of all customers in the same history (before T, so no leakage); gap_std ← 0; flagged by `n_gaps` and `is_one_time_buyer`. Spend before T−90 d covers only the history available (`history_days` records it). Why: logistic regression and K-Means reject NaN; the indicator lets any model tell "filled" from "observed". Rejected: NaN + LightGBM-only handling (blocks linear baselines and K-Means); filling 0 (reads as "buys daily").

### D20. Feature set: cumulative + fixed-window + rate features; `history_days` is not a model input (2026-12-01)
26 features (list and meaning in `ml/features/snapshot.py` FEATURES). Cumulative totals drift with history length (median tenure 44 → 125 → 194 days for train → val → test; monetary £363 → £479 → £548), so fixed windows (spend_90d, n_invoices_90d, spend_trend) and per-30-day rates are included next to them. Rates drift too (purchase days per 30 d: 0.94 → 0.51 → 0.39) because early snapshots are mostly new customers. `history_days` is constant within a snapshot, so it would act as a snapshot id the model cannot extrapolate; it stays in the table for analysis only. M5 must measure this shift (e.g. adversarial validation) before trusting val scores.

### D21. Autonomous run to the end; commit per milestone; no push; local-only deploy (2026-12-01)
Phát (2026-12-01, after M3): "You run everything to the end now. No need to ask, keep doing what you do to the end, tomorrow, I want a report and review changes." So M4–M12 run without per-step approval, each milestone still closed with the close-step docs and its own commit on `ml-platform`. Supersedes the "pause after every step" rule (D1) and the "decide together" part of D12: Claude picks the recommended deploy/monitor options, builds and tests them locally, and lists the alternatives for Phát's review. Still never done without asking: `git push` (syncs to Lovable), creating cloud resources or accounts, anything needing secrets.

### D22. Segmentation: k = 4 by a stability-gated silhouette rule; production refits on the scoring snapshot (2026-12-01)
k searched 2–10 on the val snapshot; chosen among actionable k ∈ [4, 8] with bootstrap ARI ≥ 0.80 by best silhouette → k = 4 (silhouette 0.248, ARI 0.815; runner-up k = 6: 0.226 / 0.822). Names by one-to-one assignment (Hungarian algorithm) of cluster profiles to UI-name prototypes → Champions / At Risk / New Customers / Lost Customers. Evaluated by predictive validity on val: churn 20% → 75% across segments, segment-only churn AUC 0.712. Production model refit on the scoring snapshot with the same k / features / naming, because the val model transfers poorly (ARI 0.40 vs the refit: D20 drift). Artifacts: MLflow experiment `segmentation` (model `segmenter_prod`), `data/features/segments.parquet` (gitignored). Rejected: forcing k = 6 to fill the UI's six names (worse silhouette, no evidence of six groups); k = 2–3 (best silhouette but not actionable). Shared chart style moved to `ml/viz.py`.
