"""
test_api: contract tests for the FastAPI service against the real batch outputs.

Where it sits:  `uv run pytest` -> THIS -> backend.app.main (TestClient, no network)
Inputs:         data/predictions/ written by `python -m ml.scoring.batch` (skipped if absent)
Outputs:        pass/fail
Concepts:       API contract tests (status codes, camelCase field names the React types expect),
                404 handling, input validation, latency header
"""

from __future__ import annotations

from pathlib import Path

import pytest

PRED = Path(__file__).resolve().parents[1] / "data" / "predictions" / "metadata.json"
pytestmark = pytest.mark.skipif(not PRED.exists(), reason="run `python -m ml.scoring.batch` first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from backend.app.main import app
    with TestClient(app) as c:  # `with` runs the lifespan (loads the store)
        yield c


def test_health_and_latency_header(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert float(r.headers["x-response-time-ms"]) >= 0


def test_kpis_use_camel_case_like_the_typescript_types(client):
    body = client.get("/api/v1/kpis").json()
    assert {"totalRevenue", "totalOrders", "avgOrderValue", "revenueChangePct"} <= body.keys()


@pytest.mark.parametrize("h, n", [(7, 7), (30, 30)])
def test_forecast_horizons(client, h, n):
    body = client.get(f"/api/v1/forecast/{h}").json()
    assert body["horizonDays"] == h and len(body["points"]) == n
    p = body["points"][1]
    assert p["lower"] <= p["predictedRevenue"] <= p["upper"]


def test_forecast_rejects_other_horizons(client):
    assert client.get("/api/v1/forecast/14").status_code == 422


def test_customer_filters_and_detail(client):
    rows = client.get("/api/v1/customers", params={"segment": "Champions", "risk": "Low", "limit": 5}).json()
    assert rows and all(r["segment"] == "Champions" and r["riskLevel"] == "Low" for r in rows)
    detail = client.get(f"/api/v1/customers/{rows[0]['id']}").json()
    assert {"timeline", "orders", "riskFactors", "recommendations", "clusterX"} <= detail.keys()
    assert len(detail["recommendations"]) == 10


def test_unknown_ids_return_404(client):
    assert client.get("/api/v1/customers/999999").status_code == 404
    assert client.get("/api/v1/products/NOPE").status_code == 404


def test_product_detail_and_models(client):
    d = client.get("/api/v1/products/85123A").json()
    assert d["salesHistory"] and d["relatedProducts"]
    models = client.get("/api/v1/models").json()
    assert {m["id"] for m in models} == {"churn", "clv", "segmentation", "recommendation", "forecasting"}
    assert all(m["performanceTrend"] for m in models)


def test_ops_metrics_track_requests(client):
    client.get("/api/v1/kpis")
    ops = client.get("/api/v1/ops/metrics").json()
    assert ops["/api/v1/kpis"]["count"] >= 1


# --- Contract test: API JSON keys == src/lib/types.ts fields ----------------------------------
# Why: TypeScript only checks types at COMPILE time. api-http.ts does `res.json() as T`, a type
# assertion the compiler trusts blindly, so a renamed key (predictedValue90D vs ...90d) compiles
# fine and crashes in the browser. This test reads the interfaces from types.ts and compares
# them with what the API actually sends, closing that gap from the Python side.
import re

TYPES_TS = Path(__file__).resolve().parents[1] / "src" / "lib" / "types.ts"


def ts_interfaces() -> dict[str, tuple[set[str], set[str]]]:
    """Parse `export interface X [extends Y] { field: T; opt?: T }` -> {X: (all, required)}.
    Inline object types (`{ label: string }[]`) stay on one line, so only top-level members
    (those starting a line) are captured. `extends` merges the parent's fields."""
    src = TYPES_TS.read_text()
    raw = {}
    for name, parent, body in re.findall(r"export interface (\w+)(?: extends (\w+))? \{(.*?)\n\}", src, re.S):
        fields = re.findall(r"^\s{2}(\w+)(\??):", body, re.M)
        raw[name] = (parent, {f for f, _ in fields}, {f for f, opt in fields if not opt})
    out = {}
    for name, (parent, all_f, req) in raw.items():
        if parent:
            all_f, req = all_f | raw[parent][1], req | raw[parent][2]
        out[name] = (all_f, req)
    return out


def assert_matches(obj: dict, iface: str, ifaces: dict) -> None:
    all_f, req = ifaces[iface]
    assert not (obj.keys() - all_f), f"{iface}: API sends keys the UI type lacks: {obj.keys() - all_f}"
    assert not (req - obj.keys()), f"{iface}: API is missing required keys: {req - obj.keys()}"


def test_every_endpoint_matches_the_typescript_contract(client):
    ifaces = ts_interfaces()
    get = lambda path, **params: client.get(f"/api/v1{path}", params=params).json()
    cid = get("/customers", limit=1)[0]["id"]
    checks = [  # (json object, interface name)
        (get("/kpis"), "KpiSummary"), (get("/sales")[0], "SalesPoint"),
        (get("/forecast/30"), "Forecast"), (get("/forecast/30")["points"][0], "ForecastPoint"),
        (get("/revenue-by-country")[0], "CountryRevenue"), (get("/risk-distribution")[0], "RiskDistribution"),
        (get("/insights")[0], "BusinessInsight"), (get("/segments")[0], "CustomerSegment"),
        (get("/customers", limit=1)[0], "Customer"), (get(f"/customers/{cid}"), "CustomerDetail"),
        (get(f"/customers/{cid}")["orders"][0], "CustomerOrder"),
        (get(f"/customers/{cid}")["timeline"][0], "CustomerTimePoint"),
        (get(f"/customers/{cid}")["recommendations"][0], "ProductRecommendation"),
        (get("/products")[0], "Product"), (get("/products/85123A"), "ProductDetail"),
        (get("/predictions/churn", limit=1)[0], "ChurnPrediction"), (get("/predictions/clv", limit=1)[0], "ClvPrediction"),
        (get("/predictions/recommendations", limit=1)[0], "RecommendationPrediction"),
        (get("/models")[0], "MLModel"), (get("/models")[0]["metrics"][0], "ModelMetric"),
        (get("/simulate"), "SimulationResult"), (get("/simulate")["drivers"][0], "SimulationDriver"),
    ]
    for obj, iface in checks:
        assert_matches(obj, iface, ifaces)


def test_contract_parser_catches_the_90D_bug():
    """Guard the guard: the parser must see predictedValue90d, else the test above is toothless."""
    assert "predictedValue90d" in ts_interfaces()["Customer"][1]


# --- KPI windows (dashboard 30D / 90D / 180D tabs) ---------------------------------------------
def test_kpi_window_equals_daily_sales_sum(client):
    import json
    import pandas as pd
    d = PRED.parent
    daily = pd.read_parquet(d / "daily_sales.parquet")
    end = pd.Timestamp(json.loads(PRED.read_text())["kpi_end"])
    expected = daily[(daily["date"] >= end - pd.Timedelta(days=30)) & (daily["date"] < end)]["revenue"].sum()
    k30 = client.get("/api/v1/kpis", params={"days": 30}).json()
    k90 = client.get("/api/v1/kpis", params={"days": 90}).json()
    assert k30["totalRevenue"] == pytest.approx(expected)
    assert k90["totalRevenue"] > k30["totalRevenue"] and k90["totalOrders"] > k30["totalOrders"]
    assert client.get("/api/v1/kpis", params={"days": 365}).status_code == 422  # prior window would be partial


# --- What-if simulator (D31) ------------------------------------------------------------------
def test_simulator_without_changes_reproduces_batch_predictions(client):
    """Parity: the exported arithmetic + booster must give the SAME numbers as the batch job's
    scikit-learn pipeline / LGBMRegressor for every customer we try (batch rounds 4 dp / 2 dp)."""
    import pandas as pd
    cust = pd.read_parquet(PRED.parent / "customers.parquet").sample(40, random_state=0)
    for r in cust.itertuples():
        sim = client.get("/api/v1/simulate", params={"customer_id": str(r.CustomerID)}).json()
        assert sim["churnProbability"] == pytest.approx(r.churn_probability, abs=1e-4)
        assert sim["predictedValue90d"] == pytest.approx(r.predicted_value_90d, abs=0.01)
        assert sim["riskLevel"] == r.risk_level


def test_simulator_moves_with_inputs_and_validates(client):
    base = client.get("/api/v1/simulate").json()
    cid = base["customerId"]
    lapsed = client.get("/api/v1/simulate", params={"customer_id": cid, "recency_days": 240, "n_invoices_90d": 0,
                                                    "spend_90d": 0}).json()
    assert lapsed["churnProbability"] > base["churnProbability"]  # gone quiet -> riskier
    assert lapsed["predictedValue90d"] < base["predictedValue90d"]  # and worth less next quarter
    assert lapsed["baselineChurnProbability"] == pytest.approx(base["churnProbability"])
    assert client.get("/api/v1/simulate", params={"customer_id": "999999"}).status_code == 404
    assert client.get("/api/v1/simulate", params={"spend_90d": -5}).status_code == 422


def test_products_have_derived_categories(client):
    cats = {p["category"] for p in client.get("/api/v1/products").json()}
    assert len(cats) >= 8 and "Kitchen & Dining" in cats


# --- Window consistency: every windowed view must add up to the same KPI total ---------------
@pytest.mark.parametrize("days", [30, 90, 180])
def test_windowed_products_and_countries_add_up_to_kpi_revenue(client, days):
    """Three endpoints, three tables (daily_sales, product_daily, country_daily), one truth:
    revenue in the window is the same whichever way you slice it."""
    kpi = client.get("/api/v1/kpis", params={"days": days}).json()["totalRevenue"]
    by_product = sum(p["revenue"] for p in client.get("/api/v1/products", params={"days": days}).json())
    by_country = sum(c["revenue"] for c in client.get("/api/v1/revenue-by-country", params={"days": days}).json())
    assert by_product == pytest.approx(kpi, rel=1e-9)
    assert by_country == pytest.approx(kpi, rel=1e-9)


def test_products_catalog_is_complete_and_popularity_is_a_share(client):
    rows = client.get("/api/v1/products").json()
    assert len(rows) > 3000  # the whole catalog, not a top-500 cut
    assert all(0 <= r["popularity"] <= 1 for r in rows)  # the UI renders it with percent()
    top30 = client.get("/api/v1/products", params={"days": 30, "limit": 5}).json()
    assert [r["revenue"] for r in top30] == sorted((r["revenue"] for r in top30), reverse=True)


# --- Prediction rows carry their own customer context (dashboard bug, 2026-12-04) ------------
def test_prediction_rows_carry_customer_context_and_risk_spend_covers_everyone(client):
    """Regression: the Predictions page joined the top-500 prediction lists against the first
    200 customers, so most rows showed segment "Unknown" and "revenue at high risk" summed to £0.
    Now each row carries its context, and the band totals are computed over ALL customers."""
    import pandas as pd
    cust = pd.read_parquet(PRED.parent / "customers.parquet")
    by_id = cust.set_index(cust["CustomerID"].astype(str))

    churn = client.get("/api/v1/predictions/churn", params={"limit": 5000}).json()
    assert len(churn) == len(cust)  # every scored customer, none dropped by the join
    for r in churn[:50]:  # context must be the customer's own values, not defaults
        row = by_id.loc[r["customerId"]]
        assert (r["segment"], r["recencyDays"]) == (row["segment"], row["recency_days"])
        assert r["monetary"] == pytest.approx(row["monetary"])

    clv = client.get("/api/v1/predictions/clv", params={"limit": 50}).json()
    assert all(r["segment"] == by_id.loc[r["customerId"], "segment"] for r in clv)
    recs = client.get("/api/v1/predictions/recommendations", params={"limit": 50}).json()
    assert all(r["segment"] == by_id.loc[r["customerId"], "segment"] for r in recs)

    bands = {b["level"]: b for b in client.get("/api/v1/risk-distribution").json()}
    high = cust.loc[cust["risk_level"] == "High", "monetary"].sum()
    assert high > 0 and bands["High"]["lifetimeSpend"] == pytest.approx(high)
    assert sum(b["lifetimeSpend"] for b in bands.values()) == pytest.approx(cust["monetary"].sum())


# --- Model status: no drift report means "Not monitored", not "Healthy" (D36) ----------------
def test_model_status_rule_and_endpoint_agree(client):
    from backend.app.data import model_status
    assert model_status([]) == "Not monitored"  # nothing checked: no claim of health
    assert model_status([{"feature": "x", "psi": 0.05, "status": "Stable"}]) == "Healthy"
    assert model_status([{"feature": "x", "psi": 0.05, "status": "Stable"},
                         {"feature": "y", "psi": 0.31, "status": "Drifting"}]) == "Degraded"
    # The endpoint applies the same rule to whatever drift data exists (none today).
    for m in client.get("/api/v1/models").json():
        assert m["status"] == model_status(m["drift"])
