"""
data: loads the batch-scoring outputs once and answers the API's questions from memory.

Where it sits:  main.py (lifespan startup) -> THIS (Store.load) -> data/predictions/*.parquet
                main.py routes -> Store.<method>() -> plain dicts -> schemas.py models
Inputs:         PREDICTIONS_DIR (env var; default <repo>/data/predictions) written by
                `python -m ml.scoring.batch`
Outputs:        python dicts in the field layout of backend/app/schemas.py
Concepts:       precomputed (batch) serving, read-only in-memory store, separation of the data
                layer from HTTP routing; on-demand what-if scoring (D31) with the churn model as
                exported arithmetic and the CLV model as a LightGBM booster (lightgbm only, no
                scikit-learn), individual conditional expectation (ICE: move one input, hold rest)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "predictions"

# ISO-3166 alpha-2 codes for the countries in the data (the UI's map needs a code).
COUNTRY_CODES = {
    "United Kingdom": "GB", "Germany": "DE", "France": "FR", "EIRE": "IE", "Netherlands": "NL", "Spain": "ES",
    "Belgium": "BE", "Switzerland": "CH", "Portugal": "PT", "Australia": "AU", "Norway": "NO", "Italy": "IT",
    "Channel Islands": "JE", "Finland": "FI", "Cyprus": "CY", "Sweden": "SE", "Austria": "AT", "Denmark": "DK",
    "Japan": "JP", "Poland": "PL", "Israel": "IL", "USA": "US", "Hong Kong": "HK", "Singapore": "SG",
    "Iceland": "IS", "Canada": "CA", "Greece": "GR", "Malta": "MT", "United Arab Emirates": "AE",
    "Lithuania": "LT", "Lebanon": "LB", "Czech Republic": "CZ", "Brazil": "BR", "RSA": "ZA",
    "Bahrain": "BH", "Saudi Arabia": "SA", "European Community": "EU", "Unspecified": "",
}
# Human labels for the model-card metrics (metadata keys -> what the dashboard shows).
METRIC_LABELS = {
    "test_roc_auc": "ROC-AUC (test)", "test_active_roc_auc": "ROC-AUC, recently active (test)",
    "test_brier": "Brier score (test)", "test_ece": "Calibration error, ECE (test)",
    "test_mae": "MAE (test)", "test_spearman": "Spearman rank correlation (test)",
    "test_top_decile_capture": "Top-10% revenue capture (test)",
    "test_churn_separation_auc": "Churn separation AUC (test)",
    "test_ndcg10_new": "NDCG@10, discovery (test)", "test_hit_rate10_new": "Hit rate@10, discovery (test)",
    "test_ndcg10_buy_again": "NDCG@10, buy-again (test)",
    "holdout_wape_30d": "WAPE, 30-day (held-out)", "holdout_interval80_coverage": "80% interval coverage (held-out)",
}
# Fallback category for batch outputs written before D30 added the `category` column.
UNCATEGORIZED = "Other"
TABLES = ("customers", "customer_risk_factors", "recommendations", "customer_monthly", "customer_orders",
          "products", "product_monthly", "product_related", "bought_together", "daily_sales", "forecast",
          "country_revenue", "segments", "customer_features", "product_daily", "country_daily")


def _date(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def model_status(drift: list[dict]) -> str:
    """Health of one model from its drift rows (drift.json, written by a drift job if one runs).

    No rows -> "Not monitored" (D36): nothing was checked, so "Healthy" would be a claim without
    evidence. Any input Drifting (PSI >= 0.25) -> "Degraded". Otherwise "Healthy"."""
    if not drift:
        return "Not monitored"
    return "Degraded" if any(d["status"] == "Drifting" for d in drift) else "Healthy"


@dataclass
class Store:
    directory: Path
    t: dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    product_names: pd.Series | None = None  # StockCode -> description
    features: pd.DataFrame | None = None  # CustomerID (str) -> raw model inputs at the scoring cutoff
    clv_booster: lgb.Booster | None = None  # production CLV model, for what-if scoring
    # Memo of window aggregates keyed by (table, days). Safe because the data is read-only for
    # the life of the process: the same `days` always gives the same answer (a pure function).
    _window_cache: dict = field(default_factory=dict)

    @classmethod
    def load(cls, directory: Path | str | None = None) -> "Store":
        d = Path(directory or os.environ.get("PREDICTIONS_DIR", DEFAULT_DIR))
        if not (d / "metadata.json").exists():
            raise FileNotFoundError(f"No batch outputs in {d}. Run `uv run python -m ml.scoring.batch` first.")
        s = cls(d)
        s.t = {name: pd.read_parquet(d / f"{name}.parquet") for name in TABLES}
        s.meta = json.loads((d / "metadata.json").read_text())
        drift_file = d / "drift.json"  # written by M11 monitoring; optional
        s.drift = json.loads(drift_file.read_text()) if drift_file.exists() else {}
        c = s.t["customers"]
        c["id"] = c["CustomerID"].astype(str)
        s.t["customers"] = c.set_index("id", drop=False)
        s.product_names = s.t["products"].set_index("StockCode")["Description"]
        # Index by the string id the URL carries, so a lookup is one hash probe.
        f = s.t["customer_features"]
        s.features = f.set_index(f["CustomerID"].astype(str)).drop(columns="CustomerID").astype(float)
        # LightGBM's own text format: loading needs only the lightgbm package (no pickle of a
        # scikit-learn wrapper, which would tie the API to the exact training library versions).
        s.clv_booster = lgb.Booster(model_file=str(d / s.meta["simulator"]["clv_model_file"]))
        return s

    # --- Overview ------------------------------------------------------------------------
    def kpis(self, days: int = 90) -> dict:
        """KPIs for the last `days` days vs the `days` before that (the dashboard's 30D/90D/180D).

        Windows are half-open [start, end) and end at metadata["kpi_end"] (exclusive), the day
        after the last FULL trading day, so a partial final day never deflates "now".
        Revenue / orders include guest checkouts (daily_sales covers every invoice); active
        customers can only count identified buyers (customer_orders has a CustomerID)."""
        daily, orders = self.t["daily_sales"], self.t["customer_orders"]
        end = pd.Timestamp(self.meta["kpi_end"])
        span = pd.Timedelta(days=days)

        def window(start: pd.Timestamp, stop: pd.Timestamp) -> tuple[float, int, int, float]:
            d = daily[(daily["date"] >= start) & (daily["date"] < stop)]
            o = orders[(orders["date"] >= start) & (orders["date"] < stop)]
            revenue, n_orders = float(d["revenue"].sum()), int(d["orders"].sum())
            return revenue, n_orders, int(o["CustomerID"].nunique()), revenue / n_orders if n_orders else 0.0

        now, before = window(end - span, end), window(end - 2 * span, end - span)
        pct = lambda a, b: (a - b) / b * 100 if b else 0.0  # 0 rather than NaN: JSON has no NaN
        return {"total_revenue": now[0], "total_orders": now[1], "total_customers": now[2], "avg_order_value": now[3],
                "revenue_change_pct": pct(now[0], before[0]), "orders_change_pct": pct(now[1], before[1]),
                "customers_change_pct": pct(now[2], before[2]), "aov_change_pct": pct(now[3], before[3])}

    def _window_sum(self, table: str, key: str, days: int, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Totals per `key` (StockCode / Country) for the last `days` days and the `days` before,
        on the same half-open windows as kpis(): [end - days, end) and [end - 2*days, end - days)."""
        hit = self._window_cache.get((table, days))
        if hit is not None:
            return hit
        t = self.t[table]
        end, span = pd.Timestamp(self.meta["kpi_end"]), pd.Timedelta(days=days)
        now = t[(t["date"] >= end - span) & (t["date"] < end)].groupby(key)[cols].sum()
        before = t[(t["date"] >= end - 2 * span) & (t["date"] < end - span)].groupby(key)[cols].sum()
        self._window_cache[(table, days)] = (now, before)
        return now, before

    def sales(self) -> list[dict]:
        d = self.t["daily_sales"]
        return [{"date": _date(r.date), "revenue": r.revenue, "orders": int(r.orders), "quantity": int(r.quantity),
                 "avg_order_value": r.avg_order_value} for r in d.itertuples()]

    def forecast(self, horizon: int) -> dict:
        f = self.t["forecast"]
        f = f[f["horizon_days"] == horizon]
        return {"horizon_days": horizon, "generated_at": self.meta["generated_at"],
                "total_predicted_revenue": float(f["pred"].sum()), "confidence": 0.8,
                "points": [{"date": _date(r.date), "predicted_revenue": r.pred, "lower": r.lower, "upper": r.upper}
                           for r in f.itertuples()]}

    def country_revenue(self, days: int | None = None) -> list[dict]:
        """All-time revenue by country, or the last `days` days when the dashboard sends a window."""
        if days is None:
            rows = [(r.Country, r.revenue) for r in self.t["country_revenue"].itertuples()]
        else:
            now, _ = self._window_sum("country_daily", "Country", days, ["revenue"])
            rows = list(now["revenue"].sort_values(ascending=False).items())
        return [{"country": c, "code": COUNTRY_CODES.get(c, ""), "revenue": float(v)} for c, v in rows]

    def countries(self) -> list[str]:
        return sorted(self.t["customers"]["country"].dropna().unique().tolist())

    def risk_distribution(self) -> list[dict]:
        """Risk bands from the batch metadata + lifetime spend per band, summed over ALL scored
        customers here on the server (the UI only holds one page of customers, so a client-side
        sum undercounted: it showed £0 at high risk because the first page had no High rows)."""
        spend = self.t["customers"].groupby("risk_level")["monetary"].sum()
        return [{**band, "lifetime_spend": float(spend.get(band["level"], 0.0))}
                for band in self.meta["risk_distribution"]]

    def insights(self) -> list[dict]:
        return self.meta["insights"]

    def segments(self) -> list[dict]:
        out = []
        for r in self.t["segments"].itertuples():
            out.append({"id": r.segment.lower().replace(" ", "-"), "name": r.segment, "description": r.description,
                        "customer_count": int(r.customer_count), "avg_revenue": r.avg_revenue,
                        "avg_recency_days": r.avg_recency_days, "avg_frequency": r.avg_frequency,
                        "avg_monetary": r.avg_revenue, "share": r.share, "color": r.color})
        return out

    # --- Customers -----------------------------------------------------------------------
    @staticmethod
    def _customer(r) -> dict:
        return {"id": str(r.CustomerID), "country": r.country, "segment": r.segment, "recency_days": int(r.recency_days),
                "frequency": int(r.frequency), "monetary": r.monetary, "avg_order_value": r.avg_order_value,
                "total_products": int(r.total_products), "last_purchase": _date(r.last_purchase),
                "first_purchase": _date(r.first_purchase), "churn_probability": r.churn_probability,
                "risk_level": r.risk_level, "predicted_value_90d": r.predicted_value_90d}

    def customers(self, search: str = "", segment: str = "All", risk: str = "All", country: str = "All",
                  limit: int = 200, offset: int = 0) -> list[dict]:
        c = self.t["customers"]
        if search:
            hay = c["id"] + " " + c["country"].fillna("") + " " + c["segment"]
            c = c[hay.str.lower().str.contains(search.strip().lower(), regex=False)]
        if segment != "All":
            c = c[c["segment"] == segment]
        if risk != "All":
            c = c[c["risk_level"] == risk]
        if country != "All":
            c = c[c["country"] == country]
        c = c.sort_values("predicted_value_90d", ascending=False).iloc[offset:offset + limit]
        return [self._customer(r) for r in c.itertuples()]

    def customer(self, cid: str) -> dict | None:
        if cid not in self.t["customers"].index:
            return None
        r = next(self.t["customers"].loc[[cid]].itertuples())
        i = int(cid)
        months = self.t["customer_monthly"].query("CustomerID == @i")
        orders = self.t["customer_orders"].query("CustomerID == @i").sort_values("date", ascending=False).head(20)
        factors = self.t["customer_risk_factors"].query("CustomerID == @i").sort_values("rank")
        recs = self.t["recommendations"].query("CustomerID == @i").sort_values("rank")
        detail = self._customer(r)
        top = orders["top_product"].mode()
        detail.update({
            "timeline": [{"month": m.month, "spend": m.spend, "orders": int(m.orders)} for m in months.itertuples()],
            "orders": [{"invoice_no": o.InvoiceNo, "date": _date(o.date), "items": int(o.items), "amount": o.amount,
                        "top_product": o.top_product or ""} for o in orders.itertuples()],
            "behavior": [f"{r.frequency} orders since {_date(r.first_purchase)}, average £{r.avg_order_value:,.0f} per order",
                         f"{r.total_products} distinct product{'s' if r.total_products != 1 else ''} bought" + (f"; most frequent top item: {top.iloc[0]}" if len(top) else ""),
                         f"Segment {r.segment}; predicted £{r.predicted_value_90d:,.0f} in the next 90 days"],
            "risk_factors": [{"label": f.factor, "weight": f.weight, "note": f.note} for f in factors.itertuples()],
            "recommendations": [{"customer_id": cid, "product_id": x.StockCode, "product_description": x.description or "",
                                 "score": x.score} for x in recs.itertuples()],
            "cluster_x": r.cluster_x, "cluster_y": r.cluster_y,
        })
        return detail

    def clusters(self) -> list[dict]:
        return [{"id": str(r.CustomerID), "segment": r.segment, "frequency": int(r.frequency), "monetary": r.monetary,
                 "recency_days": int(r.recency_days)} for r in self.t["customers"].itertuples()]

    # --- Products ------------------------------------------------------------------------
    @staticmethod
    def _product(r) -> dict:
        return {"id": r.StockCode, "stock_code": r.StockCode, "description": r.Description,
                "category": getattr(r, "category", UNCATEGORIZED),
                "unit_price": r.unit_price, "quantity_sold": int(r.quantity_sold), "revenue": r.revenue,
                "customer_count": int(r.customer_count), "popularity": r.popularity / 100,  # 0-1, like the UI
                "trend_pct": 0.0 if pd.isna(r.trend_pct) else r.trend_pct}

    def products(self, limit: int = 5000, days: int | None = None) -> list[dict]:
        """The catalog sorted by revenue. With `days`, revenue / quantity are the last `days` days
        and trend_pct compares them with the `days` before (products unsold in the window drop
        out); without it, all-time totals and the batch job's 90-day trend."""
        p = self.t["products"]
        if days is not None:
            now, before = self._window_sum("product_daily", "StockCode", days, ["revenue", "quantity"])
            p = p.drop(columns=["revenue", "quantity_sold", "trend_pct"]).merge(
                now.rename(columns={"quantity": "quantity_sold"}), left_on="StockCode", right_index=True)
            prev = p["StockCode"].map(before["revenue"])
            # No prior-window sales -> no meaningful % change; NaN becomes 0.0 in _product().
            p["trend_pct"] = ((p["revenue"] - prev) / prev.where(prev > 0) * 100).round(1)
        p = p.sort_values("revenue", ascending=False).head(limit)
        return [self._product(r) for r in p.itertuples()]

    def product(self, pid: str) -> dict | None:
        p = self.t["products"]
        hit = p[p["StockCode"] == pid]
        if hit.empty:
            return None
        r = next(hit.itertuples())
        detail = self._product(r)
        hist = self.t["product_monthly"].query("StockCode == @pid")
        rel = self.t["product_related"].query("StockCode == @pid")
        bt = self.t["bought_together"].query("StockCode == @pid")
        detail.update({
            "sales_history": [{"month": h.month, "revenue": h.revenue, "quantity": int(h.quantity)} for h in hist.itertuples()],
            "related_products": [{"id": x.other, "description": self.product_names.get(x.other, ""), "affinity": x.affinity}
                                 for x in rel.itertuples()],
            "bought_together": [{"id": x.other, "description": self.product_names.get(x.other, ""), "support": x.support}
                                for x in bt.itertuples()],
            "recommendation_score": r.popularity / 100,  # same 0-1 scale
        })
        return detail

    # --- What-if simulator (D31) ---------------------------------------------------------
    def _churn_probability(self, x: pd.Series) -> float:
        """Logistic regression as plain arithmetic (exported by batch.export_logreg):
        z = intercept + sum coef * (g(x) - mean) / scale, with g = log1p for skewed inputs."""
        lin = self.meta["simulator"]["churn_linear"]
        z = lin["intercept"]
        for t in lin["terms"]:
            v = np.log1p(x[t["feature"]]) if t["log1p"] else x[t["feature"]]
            z += t["coef"] * (v - t["mean"]) / t["scale"]
        return float(1.0 / (1.0 + np.exp(-z)))

    def _clv_value(self, x: pd.Series) -> float:
        """Tweedie LightGBM: Booster.predict already applies exp() to the raw score, so this is £."""
        cols = self.meta["simulator"]["clv_features"]
        return float(self.clv_booster.predict(x[cols].to_numpy(dtype=float).reshape(1, -1))[0])

    def _risk_level(self, p: float) -> str:
        low, high = self.meta["simulator"]["risk_band_edges"]  # thirds, fixed in D27
        return "Low" if p < low else "Medium" if p < high else "High"

    def simulate(self, cid: str | None, overrides: dict[str, float | None]) -> dict | None:
        """Re-score ONE customer with some inputs changed (individual conditional expectation).

        Start from the customer's real feature vector, replace the moved drivers, recompute the
        features that are pure formulas of them (same formulas as ml/features/snapshot.py), and
        hold every other input at the customer's own value. With no overrides the result must
        equal the batch prediction exactly: tests/test_api.py checks that parity."""
        spec = self.meta["simulator"]
        cid = cid or spec["default_customer_id"]
        if cid not in self.features.index:
            return None
        base = self.features.loc[cid]
        x = base.copy()
        for key, value in overrides.items():
            if value is not None:
                x[key] = float(value)
        # Derived features (snapshot.py): recency vs the customer's own rhythm, and spend momentum.
        x["recency_ratio"] = x["recency_days"] / x["gap_median"]  # gap_median >= 1 by construction
        x["spend_trend"] = np.log1p(x["spend_90d"]) - np.log1p(x["spend_prev_90d"])

        p_new, v_new = self._churn_probability(x), self._clv_value(x)
        drivers = [{"key": d["key"], "label": d["label"], "value": float(x[d["key"]]),
                    "baseline_value": float(base[d["key"]]), "min": d["min"],
                    # Widen the slider when the customer's own value is beyond the 99th percentile.
                    "max": max(d["max"], float(base[d["key"]])), "step": d["step"]} for d in spec["drivers"]]
        # Outside the 1st-99th percentile of training data the model extrapolates: say so in the UI.
        extrapolated = any(not (d["min"] <= x[d["key"]] <= d["max"]) for d in spec["drivers"])
        row = self.t["customers"].loc[cid]
        return {"customer_id": cid, "segment": row["segment"],
                "churn_probability": p_new, "risk_level": self._risk_level(p_new), "predicted_value_90d": v_new,
                "baseline_churn_probability": self._churn_probability(base),
                "baseline_predicted_value_90d": self._clv_value(base),
                "drivers": drivers, "extrapolated": bool(extrapolated)}

    # --- Predictions + models ------------------------------------------------------------
    # Each prediction row carries the customer context its table shows (segment, country,
    # recency, lifetime spend). Before, the UI looked these up in the paginated /customers list
    # and most rows fell outside that page ("Unknown", "—"). Same source table, so no join drift.
    def churn_predictions(self, limit: int) -> list[dict]:
        c = self.t["customers"].sort_values("churn_probability", ascending=False).head(limit)
        return [{"customer_id": str(r.CustomerID), "churn_probability": r.churn_probability, "risk_level": r.risk_level,
                 "predicted_at": self.meta["generated_at"], "segment": r.segment, "country": r.country,
                 "recency_days": int(r.recency_days), "monetary": float(r.monetary)} for r in c.itertuples()]

    def clv_predictions(self, limit: int) -> list[dict]:
        c = self.t["customers"].sort_values("predicted_value_90d", ascending=False).head(limit)
        return [{"customer_id": str(r.CustomerID), "predicted_value": r.predicted_value_90d, "horizon_days": 90,
                 "segment": r.segment, "country": r.country, "monetary": float(r.monetary)}
                for r in c.itertuples()]

    def recommendation_predictions(self, limit: int) -> list[dict]:
        top1 = self.t["recommendations"].query("rank == 1").sort_values("score", ascending=False).head(limit)
        # Segment per customer via an index lookup (a dict built once per call, ~4k entries).
        seg = dict(zip(self.t["customers"]["CustomerID"], self.t["customers"]["segment"]))
        # `x if isinstance(x, str) else ""`, not `x or ""`: a missing description is NaN, and NaN is
        # truthy in Python, so `NaN or ""` would return NaN and fail the str field in the schema.
        return [{"customer_id": str(r.CustomerID), "product_id": r.StockCode,
                 "product_description": r.description if isinstance(r.description, str) else "",
                 "score": r.score, "segment": seg[r.CustomerID]} for r in top1.itertuples()]

    def models(self) -> list[dict]:  # model cards for the Monitoring page; status from model_status()
        fmt = {"roc_auc": "ratio", "brier": "ratio", "ece": "ratio", "mae": "currency", "spearman": "ratio",
               "capture": "percent", "coverage": "percent", "wape": "percent", "ndcg": "ratio", "hit_rate": "percent", "auc": "ratio"}
        out = []
        for m in self.meta["models"]:
            drift = self.drift.get("models", {}).get(m["id"], [])
            status = model_status(drift)
            metrics = []
            for k, v in m["metrics"].items():
                f = next((f for key, f in fmt.items() if key in k), "number")
                # The UI's metricValue() prints percent values as-is ("6.4%"), so send 17.9, not 0.179.
                metrics.append({"key": k, "label": METRIC_LABELS.get(k, k.replace("_", " ")), "format": f,
                                "value": float(v) * 100 if f == "percent" else float(v)})
            dist = m.get("predictionDistribution", {})
            out.append({"id": m["id"], "name": m["name"], "version": m["version"], "algorithm": m["algorithm"],
                        "status": status, "last_trained": m["lastTrained"], "prediction_count": m["predictionCount"],
                        "inference_latency_ms": float(m["batchLatencyMsPerCustomer"] or 0.0), "metrics": metrics,
                        "performance_trend": m["performanceTrend"]["points"], "drift": drift,
                        "prediction_distribution": [{"bucket": str(k), "count": int(v)} for k, v in dist.items()]})
        return out
