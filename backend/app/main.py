"""
main: the FastAPI app that serves batch predictions to the React dashboard under /api/v1.

Where it sits:  uvicorn backend.app.main:app -> THIS (routes) -> data.Store -> schemas (JSON)
                React src/lib/api.ts (each function = one route below) -> HTTP -> THIS
Inputs:         HTTP requests; batch outputs in PREDICTIONS_DIR loaded once at startup
Outputs:        camelCase JSON matching src/lib/types.ts; X-Response-Time-ms header;
                /api/v1/ops/metrics with request counts and latency percentiles (M11)
Concepts:       REST API design, lifespan startup loading, dependency on a read-only store,
                response models as a contract, CORS, middleware for latency measurement
Run locally:    uv run uvicorn backend.app.main:app --reload   (docs at /docs)
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app import schemas as s
from backend.app.data import Store

STORE: Store | None = None
LATENCY: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))  # last 1,000 per route
COUNTS: dict[str, int] = defaultdict(int)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all batch outputs ONCE when the server starts (a few MB, < 1 s), not per request."""
    global STORE
    STORE = Store.load()
    yield


app = FastAPI(title="Retail Intelligence API", version="1.0", lifespan=lifespan,
              description="Serves precomputed ML predictions (batch scoring, as of 2011-12-10) to the dashboard.")
# The Vite/TanStack dev server runs on another port; browsers block cross-origin calls unless the
# API allows that origin. Comma-separated list via env var; local dev defaults.
app.add_middleware(CORSMiddleware, allow_methods=["GET"], allow_headers=["*"],
                   allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:8080").split(","))


@app.middleware("http")
async def timing(request: Request, call_next):
    """Measure server-side latency of every request; expose it as a header and keep a rolling
    window per route for /ops/metrics (the serving half of monitoring)."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    route = request.scope.get("route")
    key = getattr(route, "path", request.url.path)
    LATENCY[key].append(ms)
    COUNTS[key] += 1
    response.headers["X-Response-Time-ms"] = f"{ms:.2f}"
    return response


def store() -> Store:
    assert STORE is not None, "store not loaded"
    return STORE


API = "/api/v1"


@app.get(f"{API}/health", response_model=s.Health)
def health():
    st = store()
    return {"status": "ok", "as_of": st.meta["as_of"], "generated_at": st.meta["generated_at"],
            "customers": len(st.t["customers"])}


@app.get(f"{API}/kpis", response_model=s.KpiSummary)
def kpis(days: int = Query(90, ge=7, le=180, description="window length: last N days vs the N before")):
    # le=180: a 180-day window compares against the 180 days before it, which still fits inside
    # the data (starts 2010-12-01). Longer windows would compare against a partial period.
    return store().kpis(days)


@app.get(f"{API}/sales", response_model=list[s.SalesPoint])
def sales():
    return store().sales()


@app.get(f"{API}/forecast/{{horizon}}", response_model=s.Forecast)
def forecast(horizon: int):
    # Path params arrive as strings; Literal[7, 30] would not coerce "7", so validate explicitly.
    if horizon not in (7, 30):
        raise HTTPException(422, "horizon must be 7 or 30")
    return store().forecast(horizon)


@app.get(f"{API}/revenue-by-country", response_model=list[s.CountryRevenue])
def revenue_by_country(days: int | None = Query(None, ge=7, le=180, description="omit for all time")):
    return store().country_revenue(days)


@app.get(f"{API}/countries", response_model=list[str])
def countries():
    return store().countries()


@app.get(f"{API}/risk-distribution", response_model=list[s.RiskDistribution])
def risk_distribution():
    return store().risk_distribution()


@app.get(f"{API}/insights", response_model=list[s.BusinessInsight])
def insights():
    return store().insights()


@app.get(f"{API}/segments", response_model=list[s.CustomerSegment])
def segments():
    return store().segments()


@app.get(f"{API}/customers", response_model=list[s.Customer])
def customers(search: str = "", segment: str = "All", risk: str = "All", country: str = "All",
              limit: int = Query(200, ge=1, le=5000), offset: int = Query(0, ge=0)):
    return store().customers(search, segment, risk, country, limit, offset)


@app.get(f"{API}/customers/clusters", response_model=list[s.ClusterPoint])
def clusters():
    return store().clusters()


@app.get(f"{API}/customers/{{customer_id}}", response_model=s.CustomerDetail)
def customer(customer_id: str):
    detail = store().customer(customer_id)
    if detail is None:
        raise HTTPException(404, f"customer {customer_id} not found")
    return detail


@app.get(f"{API}/products", response_model=list[s.Product])
def products(limit: int = Query(5000, ge=1, le=5000),
             days: int | None = Query(None, ge=7, le=180, description="omit for all-time totals")):
    # Default = the whole catalog (3.8k rows, ~1 MB): the Products page filters, sorts and pages
    # it in the browser, so it needs every product, not the top 500.
    return store().products(limit, days)


@app.get(f"{API}/products/{{product_id}}", response_model=s.ProductDetail)
def product(product_id: str):
    detail = store().product(product_id)
    if detail is None:
        raise HTTPException(404, f"product {product_id} not found")
    return detail


@app.get(f"{API}/predictions/churn", response_model=list[s.ChurnPrediction])
def churn_predictions(limit: int = Query(500, ge=1, le=5000)):
    return store().churn_predictions(limit)


@app.get(f"{API}/predictions/clv", response_model=list[s.ClvPrediction])
def clv_predictions(limit: int = Query(500, ge=1, le=5000)):
    return store().clv_predictions(limit)


# response_model is also an output FILTER: with ProductRecommendation here, FastAPI would drop
# the `segment` key that data.py adds. RecommendationPrediction = ProductRecommendation + segment.
@app.get(f"{API}/predictions/recommendations", response_model=list[s.RecommendationPrediction])
def recommendation_predictions(limit: int = Query(500, ge=1, le=5000)):
    return store().recommendation_predictions(limit)


@app.get(f"{API}/simulate", response_model=s.SimulationResult)
def simulate(customer_id: str | None = None,
             recency_days: float | None = Query(None, ge=0, le=1000),
             n_invoices_90d: float | None = Query(None, ge=0, le=500),
             spend_90d: float | None = Query(None, ge=0, le=1_000_000),
             aov: float | None = Query(None, gt=0, le=1_000_000)):
    """What-if (D31): re-score one customer with the REAL churn + CLV models after moving up to
    four inputs; omitted inputs keep the customer's own values. GET, not POST: it is a pure,
    cacheable read (same query -> same answer), which React Query and HTTP caches understand.
    Query bounds reject nonsense (negative spend) with a 422 before any model runs."""
    result = store().simulate(customer_id, {"recency_days": recency_days, "n_invoices_90d": n_invoices_90d,
                                            "spend_90d": spend_90d, "aov": aov})
    if result is None:
        raise HTTPException(404, f"customer {customer_id} not found")
    return result


@app.get(f"{API}/models", response_model=list[s.MLModel])
def models():
    return store().models()


@app.get(f"{API}/ops/metrics")
def ops_metrics():
    """Serving health: request count and latency percentiles per route (rolling 1,000)."""
    out = {}
    for route, values in LATENCY.items():
        v = np.array(values)
        out[route] = {"count": COUNTS[route], "p50_ms": round(float(np.percentile(v, 50)), 2),
                      "p95_ms": round(float(np.percentile(v, 95)), 2), "max_ms": round(float(v.max()), 2)}
    return out
