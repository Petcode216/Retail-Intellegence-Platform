"""
scoring.batch: the production batch job. Refit every selected model on all labeled history,
score "today" (2011-12-10), and write tidy tables the API (M10) serves to the dashboard.

Where it sits:  `python -m ml.scoring.batch` -> run()
                    -> refit churn + CLV on training_cutoffs(SCORE) (01-14 ... 09-11)
                    -> score the 2011-12-10 snapshot; segments refit on it (D22)
                    -> recommendations from all history; forecast from 2011-12-09 (D27)
                    -> product / sales / KPI tables, model metadata, drift reference (for M11)
                    -> data/predictions/*.parquet + metadata.json + drift_reference.json
Inputs:         snapshots.parquet, processed tables, selected configs + test metrics (M5-M9a)
Outputs:        one parquet per UI entity (customers, recommendations, forecast, ...)
Concepts:       batch (offline) inference, production refit on all labeled data, model
                metadata/versioning, per-prediction explanations for linear models
                (coefficient x standardized value), reference distributions for drift checks
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml import config
from ml.churn import train as churn
from ml.clv import train as clv
from ml.features.snapshot import FEATURES, history_at
from ml.forecasting import train as fc
from ml.pipeline.categories import categorize_series, coverage as category_coverage
from ml.recommendation import train as rec
from ml.segmentation import train as seg
from ml.tracking import file_hash, git_commit

log = logging.getLogger(__name__)
OUT_DIR = config.FEATURES_DIR.parent / "predictions"  # data/predictions (gitignored)
REFERENCE_CUTOFF = config.TEST_CUTOFF  # latest snapshot the production model trained on (drift baseline)
FORECAST_ORIGIN = pd.Timestamp("2011-12-09")  # day after the last full day (D27 alignment)
KPI_END = pd.Timestamp("2011-12-09")  # exclusive: last full day 2011-12-08 (D27)

# Risk bands = probability thirds, fixed in D27 before seeing test results.
RISK_BANDS = ((1 / 3, "Low"), (2 / 3, "Medium"), (np.inf, "High"))
SEGMENT_COLORS = {"Champions": "#257de0", "At Risk": "#f47230", "New Customers": "#00b894",
                  "Lost Customers": "#f2a600", "Loyal Customers": "#ee7fac", "Potential Loyalists": "#6a4ce2"}
SEGMENT_DESCRIPTIONS = {
    "Champions": "Bought recently and often, highest spend. Lowest churn risk.",
    "At Risk": "Repeat buyers with mid-level spend who have gone quiet for about two months.",
    "New Customers": "First purchase within the last few weeks; most have bought only once.",
    "Lost Customers": "Long silent, usually a single small order.",
}


def risk_level(p: np.ndarray) -> np.ndarray:
    """Map churn probabilities to the fixed UI bands (thirds)."""
    return np.select([p < RISK_BANDS[0][0], p < RISK_BANDS[1][0]], [RISK_BANDS[0][1], RISK_BANDS[1][1]], RISK_BANDS[2][1])


def logreg_contributions(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Per-customer explanation of a logistic regression: coefficient x standardized feature.

    For a linear model this decomposition is exact: the log-odds = intercept + sum of these
    terms, so each term says how much that feature pushed THIS customer's risk up (> 0) or
    down (< 0) relative to an average customer."""
    Z = pipe[:-1].transform(X)
    names = [n.split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
    return pd.DataFrame(Z * pipe[-1].coef_[0], columns=names, index=X.index)


# Correlated features share credit unpredictably in a linear model (recency_days vs
# recency_ratio, gap_mean vs gap_median carry opposite-sign coefficients). Summing the
# contributions within a concept cancels that and gives explanations a person can read (D28).
#
# Recency and buying rhythm are ONE group (D33, amends D28). recency_ratio is DEFINED as
# recency_days / gap_median (ml/features/snapshot.py), so in log space it is
# log(recency) - log(gap): half recency, half rhythm. Fitted together, the model put the positive
# recency effect on recency_ratio (+0.45) and a NEGATIVE coefficient on recency_days (-0.29).
# With recency and rhythm in separate groups, the ratio's gap half could not cancel against the
# gap features, and 60% of customers who bought within 7 days were told "Recency" raised their
# risk (e.g. customer 14646, ordered 2 days ago, churn 0.4%). Merged: 16%, and those are slow buyers
# whose long usual gap is the real signal. A derived feature must share a group with its inputs.
FACTOR_GROUPS = {
    "Recency & rhythm": ["recency_days", "recency_ratio", "gap_mean", "gap_median", "gap_std", "is_one_time_buyer"],
    "Recent activity": ["n_invoices_90d", "purchase_days_per_30d"],
    "Spend level": ["spend_90d", "spend_prev_90d", "spend_per_30d", "aov", "avg_lines_per_invoice", "median_unit_price"],
    "Spend trend": ["spend_trend"],
    "Returns": ["has_returned", "return_rate"],
    "Market": ["is_uk"],
}


def factor_note(group: str, r: pd.Series) -> str:
    """One human-readable line of evidence per factor, from the customer's raw values."""
    if group == "Recency & rhythm":
        # State both halves of the group, so the reader sees WHY it pushes risk up: either the
        # customer is overdue against their own rhythm, or the rhythm itself is slow/one-off.
        if r.is_one_time_buyer:
            return f"Only one purchase so far, {r.recency_days:.0f} days ago"
        return f"Last order {r.recency_days:.0f} days ago; usually orders every ~{r.gap_median:.0f} days"
    if group == "Recent activity":
        return f"{r.n_invoices_90d:.0f} orders in the last 90 days"
    if group == "Spend level":
        # Typical item price included: a high median_unit_price (one-off big-ticket buys) is often
        # what drives this group up, and without it the note would not explain the push.
        return (f"£{r.spend_per_30d:,.0f} per month, average order £{r.aov:,.0f}, "
                f"typical item £{r.median_unit_price:,.2f}")
    if group == "Spend trend":
        return f"Last 90 days £{r.spend_90d:,.0f} vs £{r.spend_prev_90d:,.0f} the 90 days before"
    if group == "Returns":
        # The model learned that customers who return items are MORE engaged (they keep buying),
        # so "no returns" nudges risk up slightly; say so rather than imply returns are good.
        return f"Return rate {r.return_rate:.0%}" if r.has_returned else "No returns (returners tend to keep buying)"
    return "UK customer" if r.is_uk else "Export customer"


MIN_FACTOR_WEIGHT = 0.05  # log-odds; smaller pushes are noise, not worth showing


def top_risk_factors(contrib: pd.DataFrame, raw: pd.DataFrame, ids: pd.Series, n: int = 3,
                     min_weight: float = MIN_FACTOR_WEIGHT) -> pd.DataFrame:
    """The n concept groups that raise each customer's churn risk most, RELATIVE TO TODAY'S
    AVERAGE CUSTOMER (contributions centered on the scored population, then summed per group).
    Only positive (risk-raising) groups are listed, as the UI's riskFactors expects."""
    centered = contrib - contrib.mean()
    groups = {g: [f for f in fs if f in centered.columns] for g, fs in FACTOR_GROUPS.items()}
    G = pd.DataFrame({g: centered[fs].sum(axis=1) for g, fs in groups.items() if fs})
    G["CustomerID"] = ids.to_numpy()
    long = G.melt(id_vars="CustomerID", var_name="factor", value_name="weight")
    long = long[long["weight"] >= min_weight].sort_values(["CustomerID", "weight"], ascending=[True, False])
    long = long.groupby("CustomerID").head(n).copy()
    long["rank"] = long.groupby("CustomerID").cumcount() + 1
    raw_by_id = raw.assign(CustomerID=ids.to_numpy()).set_index("CustomerID")
    long["note"] = [factor_note(g, raw_by_id.loc[c]) for c, g in zip(long["CustomerID"], long["factor"])]
    long["weight"] = long["weight"].round(4)
    return long[["CustomerID", "rank", "factor", "weight", "note"]].reset_index(drop=True)


def export_logreg(pipe, features: list[str]) -> dict:
    """Flatten the fitted churn Pipeline(prep -> scale -> clf) into plain numbers (D31).

    A logistic regression is just arithmetic once fitted:
        z = intercept + sum_f coef_f * (g_f(x_f) - mean_f) / scale_f,   p = 1 / (1 + e^-z)
    where g_f is log1p for skewed features and identity otherwise. Exporting these numbers lets
    the API score what-if inputs with NO scikit-learn at serving time, and the parity test
    (tests/test_api.py) proves the arithmetic reproduces pipe.predict_proba exactly."""
    # Names come out of the ColumnTransformer as "log__recency_days" / "pass__is_uk": the prefix
    # says which transform the column went through, and the ORDER matches scaler/coef arrays.
    names = [n.split("__", 1) for n in pipe[:-1].get_feature_names_out()]
    scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    terms = [{"feature": f, "log1p": kind == "log", "mean": float(m), "scale": float(s), "coef": float(c)}
             for (kind, f), m, s, c in zip(names, scaler.mean_, scaler.scale_, clf.coef_[0])]
    assert sorted(t["feature"] for t in terms) == sorted(features), "export lost or renamed a feature"
    return {"intercept": float(clf.intercept_[0]), "terms": terms}


# What-if simulator drivers (D31): the 4 inputs a person can move on the Predictions page.
# They map to the Lovable sliders' ideas (recency / frequency / monetary / AOV) but use the
# model's real window features. Everything else stays at the chosen customer's own values.
SIM_DRIVERS = [
    {"key": "recency_days", "label": "Days since last purchase", "step": 1},
    {"key": "n_invoices_90d", "label": "Orders in the last 90 days", "step": 1},
    {"key": "spend_90d", "label": "Spend in the last 90 days (£)", "step": 10},
    {"key": "aov", "label": "Average order value (£)", "step": 5},
]


def simulator_spec(train: pd.DataFrame, score: pd.DataFrame, p_churn: np.ndarray) -> dict:
    """Slider ranges + the default customer for the what-if simulator.

    Ranges are the 1st-99th percentile of the TRAINING rows: inside them the model has seen
    similar values; outside, it extrapolates (the API flags that). The default customer is a
    repeat buyer whose churn probability is closest to the median, i.e. a typical starting point."""
    drivers = []
    for d in SIM_DRIVERS:
        lo, hi = train[d["key"]].quantile([0.01, 0.99]).astype(float)
        drivers.append({**d, "min": round(lo, 2), "max": round(hi, 2)})
    repeat = score["n_invoices"].to_numpy() >= 2
    p = np.where(repeat, p_churn, np.nan)
    default_idx = int(np.nanargmin(np.abs(p - np.nanmedian(p))))
    return {"drivers": drivers, "default_customer_id": str(score["CustomerID"].iloc[default_idx]),
            "risk_band_edges": [RISK_BANDS[0][0], RISK_BANDS[1][0]]}


def pct_change(now: float, before: float) -> float:
    return float((now - before) / before * 100) if before else float("nan")


def kpis(sales: pd.DataFrame, end: pd.Timestamp = KPI_END, days: int = 30) -> dict:
    """Totals over all data + change % of the last 30 days vs the 30 days before (D27)."""
    def window(a, b):
        w = sales[(sales["InvoiceDate"] >= a) & (sales["InvoiceDate"] < b)]
        rev, orders = w["TotalPrice"].sum(), w["InvoiceNo"].nunique()
        return rev, orders, w["CustomerID"].nunique(), rev / orders if orders else 0.0
    d = pd.Timedelta(days=days)
    now, before = window(end - d, end), window(end - 2 * d, end - d)
    orders = sales["InvoiceNo"].nunique()
    return {"totalRevenue": float(sales["TotalPrice"].sum()), "totalOrders": int(orders),
            "totalCustomers": int(sales["CustomerID"].nunique()),
            "avgOrderValue": float(sales["TotalPrice"].sum() / orders),
            "revenueChangePct": pct_change(now[0], before[0]), "ordersChangePct": pct_change(now[1], before[1]),
            "customersChangePct": pct_change(now[2], before[2]), "aovChangePct": pct_change(now[3], before[3])}


def histogram_reference(values: pd.Series, n_bins: int = 10) -> dict:
    """Decile bin edges + proportions of a reference distribution (inputs for PSI in M11).
    Edges from quantiles; duplicates collapsed (binary/heavily tied features get fewer bins)."""
    v = values.astype(float).to_numpy()
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([v.min(), v.min() + 1e-9])
    inner = edges[1:-1]
    props = np.bincount(np.searchsorted(inner, v, side="right"), minlength=len(edges) - 1) / len(v)
    return {"inner_edges": inner.tolist(), "proportions": props.tolist()}


# ------------------------------------------------------------------------------------------
# Main job
# ------------------------------------------------------------------------------------------


def run() -> dict:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snaps = pd.read_parquet(config.SNAPSHOTS_PATH)
    tx = pd.read_parquet(config.PROCESSED_DIR / "customer_transactions.parquet")
    rv = pd.read_parquet(config.PROCESSED_DIR / "reversed_purchases.parquet")
    sales = pd.read_parquet(config.PROCESSED_DIR / "transactions_cleaned.parquet")
    products_master = pd.read_parquet(config.PROCESSED_DIR / "products.parquet")
    se = json.loads((config.FEATURES_DIR.parent.parent / "reports" / "system_eval_metrics.json").read_text())
    train, score = churn.split_frames(snaps, config.SCORE_CUTOFF)
    reference = snaps[snaps["cutoff"] == REFERENCE_CUTOFF]
    timings = {}

    # --- Churn + CLV: production refit on every labeled snapshot, score today -------------
    t = time.perf_counter()
    ccfg = churn.load_selected()
    churn_model = churn.fit_model(ccfg, train)
    p_churn = churn.predict_proba(churn_model, ccfg, score)
    contrib = logreg_contributions(churn_model, score[ccfg["features"]].astype(float))
    factors = top_risk_factors(contrib, score[ccfg["features"]], score["CustomerID"])
    timings["churn"] = time.perf_counter() - t

    t = time.perf_counter()
    vcfg = clv.load_selected()
    clv_model = clv.fit_clv(vcfg, train)
    p_clv = clv.predict_clv(clv_model, vcfg, score)
    timings["clv"] = time.perf_counter() - t

    # --- Segments: refit on the scoring snapshot (D22) -----------------------------------
    t = time.perf_counter()
    Xs = score[seg.CLUSTER_FEATURES].astype(float)
    segm = seg.make_segmenter(4).fit(Xs)
    seg_names = pd.Series(segm.predict(Xs)).map(seg.name_clusters(seg.cluster_profiles(segm, Xs))).to_numpy()
    from sklearn.decomposition import PCA
    xy = PCA(n_components=2, random_state=seg.SEED).fit_transform(seg._scaled(segm, Xs))
    timings["segmentation"] = time.perf_counter() - t

    # --- Customers table ---------------------------------------------------------------
    hist = history_at(tx, rv, config.SCORE_CUTOFF)
    country = (hist.groupby(["CustomerID", "Country"]).size().rename("n").reset_index()
               .sort_values(["CustomerID", "n"], ascending=[True, False]).drop_duplicates("CustomerID")
               .set_index("CustomerID")["Country"])
    first_last = hist.groupby("CustomerID")["InvoiceDate"].agg(["min", "max"])
    customers = pd.DataFrame({
        "CustomerID": score["CustomerID"].to_numpy(),
        "country": score["CustomerID"].map(country).to_numpy(),
        "segment": seg_names,
        "recency_days": score["recency_days"].to_numpy(),
        "frequency": score["n_invoices"].to_numpy(),
        "monetary": score["monetary"].round(2).to_numpy(),
        "avg_order_value": score["aov"].round(2).to_numpy(),
        "total_products": score["distinct_products"].to_numpy(),
        "first_purchase": score["CustomerID"].map(first_last["min"]).to_numpy(),
        "last_purchase": score["CustomerID"].map(first_last["max"]).to_numpy(),
        "churn_probability": p_churn.round(4),
        "risk_level": risk_level(p_churn),
        "predicted_value_90d": p_clv.round(2),
        "cluster_x": xy[:, 0].round(4), "cluster_y": xy[:, 1].round(4),
    })

    # --- Recommendations (discovery model, all history) -----------------------------------
    t = time.perf_counter()
    rcfg = rec.load_selected()["new"]
    rec_model = rec.fit_recommender(rcfg, hist, config.SCORE_CUTOFF)
    recs = rec.recommend(rec_model, customers["CustomerID"].tolist(), exclude_seen=True, with_scores=True)
    names = products_master.set_index("StockCode")["Description"]
    recommendations = pd.DataFrame([(c, r + 1, code, s) for c, lst in recs.items() for r, (code, s) in enumerate(lst)],
                                   columns=["CustomerID", "rank", "StockCode", "score"])
    recommendations["description"] = recommendations["StockCode"].map(names)
    timings["recommendation"] = time.perf_counter() - t

    # --- Customer detail tables ---------------------------------------------------------
    cust_tx = tx.copy()
    cust_tx["month"] = cust_tx["InvoiceDate"].dt.to_period("M").astype(str)
    customer_monthly = (cust_tx.groupby(["CustomerID", "month"])
                        .agg(spend=("TotalPrice", "sum"), orders=("InvoiceNo", "nunique")).reset_index())
    top_line = cust_tx.sort_values("TotalPrice", ascending=False).drop_duplicates("InvoiceNo").set_index("InvoiceNo")["Description"]
    customer_orders = (cust_tx.groupby(["CustomerID", "InvoiceNo"])
                       .agg(date=("InvoiceDate", "min"), items=("Quantity", "sum"), amount=("TotalPrice", "sum")).reset_index())
    customer_orders["top_product"] = customer_orders["InvoiceNo"].map(top_line)

    # --- Products ----------------------------------------------------------------------
    recent = sales[sales["InvoiceDate"] >= config.SCORE_CUTOFF - config.HORIZON]
    prev = sales[(sales["InvoiceDate"] >= config.SCORE_CUTOFF - 2 * config.HORIZON) & (sales["InvoiceDate"] < config.SCORE_CUTOFF - config.HORIZON)]
    buyers_recent = recent.groupby("StockCode")["CustomerID"].nunique()
    rev_recent, rev_prev = recent.groupby("StockCode")["TotalPrice"].sum(), prev.groupby("StockCode")["TotalPrice"].sum()
    products = products_master.rename(columns={"unit_price_median": "unit_price"}).copy()
    products["customer_count"] = products["StockCode"].map(sales.groupby("StockCode")["CustomerID"].nunique()).fillna(0).astype(int)
    products["popularity"] = (100 * products["StockCode"].map(buyers_recent).fillna(0) / buyers_recent.max()).round(1)
    products["trend_pct"] = ((products["StockCode"].map(rev_recent).fillna(0) - products["StockCode"].map(rev_prev).fillna(0))
                             / products["StockCode"].map(rev_prev).replace(0, np.nan) * 100).round(1)
    # Category from description keywords (D30): the data has none; coverage is logged, not assumed.
    products["category"] = categorize_series(products["Description"])
    cat_cov = category_coverage(products)
    log.info("categories cover %.0f%% of products, %.0f%% of revenue",
             100 * cat_cov["product_share"], 100 * cat_cov["revenue_share"])
    sales_m = sales.assign(month=sales["InvoiceDate"].dt.to_period("M").astype(str))
    product_monthly = sales_m.groupby(["StockCode", "month"]).agg(revenue=("TotalPrice", "sum"), quantity=("Quantity", "sum")).reset_index()
    S = rec_model.S.tocoo()
    product_related = pd.DataFrame({"StockCode": rec_model.items[S.row], "other": rec_model.items[S.col], "affinity": S.data.round(4)})
    product_related = product_related.sort_values(["StockCode", "affinity"], ascending=[True, False]).groupby("StockCode").head(5)
    bought_together = rec.bought_together(sales)

    # --- Sales, forecast, countries ----------------------------------------------------
    daily_sales = (sales.groupby(sales["InvoiceDate"].dt.normalize())
                   .agg(revenue=("TotalPrice", "sum"), orders=("InvoiceNo", "nunique"), quantity=("Quantity", "sum"))
                   .rename_axis("date").reset_index())
    daily_sales["avg_order_value"] = daily_sales["revenue"] / daily_sales["orders"]
    # Day-level product and country totals, so the API can answer "top products / countries in the
    # last N days" for any N the dashboard asks (30/90/180) without the raw transactions.
    day = sales["InvoiceDate"].dt.normalize().rename("date")
    product_daily = (sales.groupby(["StockCode", day]).agg(revenue=("TotalPrice", "sum"), quantity=("Quantity", "sum"))
                     .reset_index())
    country_daily = sales.groupby(["Country", day])["TotalPrice"].sum().rename("revenue").reset_index()
    t = time.perf_counter()
    fsel = fc.load_selected()
    q = {k: tuple(v) for k, v in fsel["interval_log_ratio_q10_q90"].items()}
    series = fc.daily_series(sales)
    raw_fc = fc.forecast(fsel["name"], series, FORECAST_ORIGIN, 31)  # 12-09 .. 01-08
    raw_fc = raw_fc[raw_fc["date"] >= config.SCORE_CUTOFF].reset_index(drop=True)  # UI starts 12-10
    fc30 = fc.interval_bounds(raw_fc, q)
    forecast = pd.concat([fc30.head(7).assign(horizon_days=7), fc30.assign(horizon_days=30)], ignore_index=True)
    timings["forecasting"] = time.perf_counter() - t
    country_revenue = sales.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False).rename("revenue").reset_index()

    # --- Segment summary + risk distribution + insights -----------------------------------
    seg_summary = (customers.groupby("segment").agg(customer_count=("CustomerID", "size"), avg_revenue=("monetary", "mean"),
                                                    avg_recency_days=("recency_days", "mean"), avg_frequency=("frequency", "mean"),
                                                    avg_predicted_value_90d=("predicted_value_90d", "mean")).reset_index())
    seg_summary["share"] = seg_summary["customer_count"] / len(customers)
    seg_summary["description"] = seg_summary["segment"].map(SEGMENT_DESCRIPTIONS)
    seg_summary["color"] = seg_summary["segment"].map(SEGMENT_COLORS)
    risk_dist = customers["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    risk_distribution = [{"level": k, "count": int(v), "share": float(v / len(customers))} for k, v in risk_dist.items()]
    total_clv = customers["predicted_value_90d"].sum()
    champ = customers[customers["segment"] == "Champions"]
    high_value_high_risk = customers[(customers["risk_level"] == "High") & (customers["monetary"] >= customers["monetary"].quantile(0.75))]
    insights = [
        {"kind": "Opportunity", "text": f"Champions are {len(champ) / len(customers):.0%} of customers but {champ['predicted_value_90d'].sum() / total_clv:.0%} of predicted 90-day revenue."},
        {"kind": "Risk", "text": f"{len(high_value_high_risk)} top-quartile spenders are in the High churn band; they spent £{high_value_high_risk['monetary'].sum():,.0f} so far."},
        {"kind": "Opportunity", "text": f"Reorder lists hit {se['recs']['all']['selected']['hit_rate']:.0%} of customers on the test quarter: reorder reminders are the cheapest win."},
        {"kind": "Watch", "text": "Churn probabilities ran ~9 points high in the Q4 test window: read them as a ranking; recalibrate on the latest labeled quarter."},
    ]

    # --- Model metadata (monitoring page) + drift reference (M11) ------------------------
    n = len(customers)
    batch_ms = lambda key: round(1000 * timings[key] / n, 4)
    version = f"{datetime.now(timezone.utc):%Y.%m.%d}-{git_commit()}"
    trained = datetime.now(timezone.utc).isoformat(timespec="seconds")
    hist_buckets = lambda v, edges, labels: pd.cut(v, edges, labels=labels, include_lowest=True).value_counts().reindex(labels).fillna(0).astype(int).to_dict()
    models = [
        {"id": "churn", "name": "Churn (90-day inactivity)", "version": version, "algorithm": "Logistic regression (18 window/rate features)",
         "lastTrained": trained, "predictionCount": n, "batchLatencyMsPerCustomer": batch_ms("churn"),
         "metrics": {"test_roc_auc": se["churn"]["all"]["roc_auc"], "test_active_roc_auc": se["churn"]["active"]["roc_auc"],
                     "test_brier": se["churn"]["all"]["brier"], "test_ece": se["churn"]["all"]["ece"]},
         "trainedOnCutoffs": [str(t.date()) for t in churn.training_cutoffs(config.SCORE_CUTOFF)],
         # Sixths, so every bar sits inside ONE risk band (Low < 1/3 <= Medium < 2/3 <= High):
         # bars 1-2 Low, 3-4 Medium, 5-6 High. Fifths would straddle the band edges.
         "predictionDistribution": hist_buckets(p_churn, [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1],
                                                ["0-17%", "17-33%", "33-50%", "50-67%", "67-83%", "83-100%"])},
        {"id": "clv", "name": "Customer value (90 days)", "version": version, "algorithm": "LightGBM, Tweedie loss",
         "lastTrained": trained, "predictionCount": n, "batchLatencyMsPerCustomer": batch_ms("clv"),
         "metrics": {"test_mae": se["clv"]["selected"]["mae"], "test_spearman": se["clv"]["selected"]["spearman"],
                     "test_top_decile_capture": se["clv"]["selected"]["top_decile_capture"]},
         "trainedOnCutoffs": [str(t.date()) for t in churn.training_cutoffs(config.SCORE_CUTOFF)],
         "predictionDistribution": hist_buckets(p_clv, [0, 100, 500, 1000, 5000, np.inf], ["<£100", "£100-500", "£500-1k", "£1k-5k", ">£5k"])},
        {"id": "segmentation", "name": "Customer segments", "version": version, "algorithm": "K-Means (k = 4)",
         "lastTrained": trained, "predictionCount": n, "batchLatencyMsPerCustomer": batch_ms("segmentation"),
         "metrics": {"test_churn_separation_auc": se["segments"]["churn_separation_auc"]},
         "predictionDistribution": customers["segment"].value_counts().to_dict()},
        {"id": "recommendation", "name": "Recommendations (discovery)", "version": version, "algorithm": "Item-item CF (cosine, 20 neighbors)",
         "lastTrained": trained, "predictionCount": int(len(recommendations)), "batchLatencyMsPerCustomer": batch_ms("recommendation"),
         "metrics": {"test_ndcg10_new": se["recs"]["new"]["selected"]["ndcg"], "test_hit_rate10_new": se["recs"]["new"]["selected"]["hit_rate"],
                     "test_ndcg10_buy_again": se["recs"]["all"]["selected"]["ndcg"]}},
        {"id": "forecasting", "name": "Revenue forecast", "version": version, "algorithm": "ARIMAX(1,1,1) on log revenue + weekday dummies",
         "lastTrained": trained, "predictionCount": int(len(fc30)), "batchLatencyMsPerCustomer": None,
         "metrics": {"holdout_wape_30d": se["forecast"][fsel["name"]]["h30_wape"], "holdout_interval80_coverage": se["forecast"]["interval_80_coverage"]}},
    ]
    # Performance trend per model: the selection-time (val / backtest) score next to the test
    # score, so the monitoring page can show whether quality held on unseen data.
    reports = config.FEATURES_DIR.parent.parent / "reports"
    cm = json.loads((reports / "churn_metrics.json").read_text())
    vm = json.loads((reports / "clv_metrics.json").read_text())
    rm = json.loads((reports / "recommendation_metrics.json").read_text())
    fm = json.loads((reports / "forecasting_metrics.json").read_text())
    sm = json.loads((reports / "segmentation_metrics.json").read_text())
    rec_val = next(r for r in rm["leaderboard"] if r["name"] == rcfg["name"] and r["track"] == "new")
    fc_val = next(r for r in fm["leaderboard"] if r["name"] == fsel["name"])
    trends = {
        "churn": ("ROC-AUC", cm["val_detail"]["selected_all"]["roc_auc"], se["churn"]["all"]["roc_auc"]),
        "clv": ("Spearman", vm["val_detail"]["selected_all"]["spearman"], se["clv"]["selected"]["spearman"]),
        "segmentation": ("Churn separation AUC", sm["metrics"]["churn_separation_auc_val"], se["segments"]["churn_separation_auc"]),
        "recommendation": ("NDCG@10 (discovery)", rec_val["ndcg"], se["recs"]["new"]["selected"]["ndcg"]),
        "forecasting": ("WAPE 30 d", fc_val["h30_wape"], se["forecast"][fsel["name"]]["h30_wape"]),
    }
    for m in models:
        label, val_v, test_v = trends[m["id"]]
        m["performanceTrend"] = {"metric": label, "points": [{"period": "Validation / backtest", "value": float(val_v)},
                                                              {"period": "Test (held out)", "value": float(test_v)}]}
    model_inputs = sorted(set(ccfg["features"]) | set(vcfg["features"]))
    drift_reference = {"reference_cutoff": str(REFERENCE_CUTOFF.date()), "n": int(len(reference)),
                       "features": {f: histogram_reference(reference[f]) for f in model_inputs},
                       "churn_score": histogram_reference(pd.Series(churn.predict_proba(churn_model, ccfg, reference))),
                       "clv_score": histogram_reference(pd.Series(clv.predict_clv(clv_model, vcfg, reference)))}

    # --- What-if simulator artifacts (D31) -------------------------------------------------
    # The API re-scores edited inputs on demand, so it needs (1) each customer's raw model
    # inputs, (2) the churn model as plain numbers, (3) the CLV booster as LightGBM's own
    # text format (loadable with lightgbm alone: no scikit-learn wrapper, no pickle).
    customer_features = score[["CustomerID"] + model_inputs].reset_index(drop=True)
    churn_linear = export_logreg(churn_model, ccfg["features"])
    clv_model.booster_.save_model(str(OUT_DIR / "clv_lgbm.txt"))
    simulator = {**simulator_spec(train, score, p_churn), "churn_features": ccfg["features"],
                 "clv_features": vcfg["features"], "churn_linear": churn_linear, "clv_model_file": "clv_lgbm.txt"}

    # --- Write ---------------------------------------------------------------------------
    tables = {"customers": customers, "customer_risk_factors": factors, "recommendations": recommendations,
              "customer_monthly": customer_monthly, "customer_orders": customer_orders, "products": products,
              "product_monthly": product_monthly, "product_related": product_related, "bought_together": bought_together,
              "daily_sales": daily_sales, "forecast": forecast, "country_revenue": country_revenue, "segments": seg_summary,
              "customer_features": customer_features, "product_daily": product_daily, "country_daily": country_daily}
    for name, df in tables.items():
        df.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
    metadata = {"generated_at": trained, "as_of": str(config.SCORE_CUTOFF.date()), "git_commit": git_commit(),
                "snapshot_hash": file_hash(config.SNAPSHOTS_PATH), "kpis": kpis(sales), "risk_distribution": risk_distribution,
                # KPI windows end here (exclusive): the API computes "last N days vs the N before" from
                # daily_sales + customer_orders for whatever N the dashboard asks for.
                "kpi_end": str(KPI_END.date()), "category_coverage": cat_cov, "simulator": simulator,
                "insights": insights, "models": models, "forecast_origin": str(FORECAST_ORIGIN.date()),
                "row_counts": {k: int(len(v)) for k, v in tables.items()}, "runtime_s": round(time.perf_counter() - t0, 2)}
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    (OUT_DIR / "drift_reference.json").write_text(json.dumps(drift_reference, indent=2))
    log.info("wrote %d tables to %s in %.1f s", len(tables), OUT_DIR, metadata["runtime_s"])
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    m = run()
    print(json.dumps({k: m[k] for k in ("as_of", "kpis", "risk_distribution", "row_counts", "runtime_s")}, indent=1, default=str))
    print(json.dumps(m["insights"], indent=1))
