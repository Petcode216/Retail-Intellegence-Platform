"""
schemas: Pydantic response models that mirror the frontend contract in src/lib/types.ts.

Where it sits:  main.py routes (response_model=...) -> THIS -> JSON in camelCase for React
Inputs:         python dicts / values built in data.py
Outputs:        validated, camelCase JSON (field `avg_order_value` is sent as `avgOrderValue`)
Concepts:       API contract / schema-first design, Pydantic v2 models, alias generators,
                Literal types for enums, response validation (FastAPI rejects drifting shapes)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

SegmentName = Literal["Champions", "Loyal Customers", "Potential Loyalists", "New Customers",
                      "At Risk", "Lost Customers"]
RiskLevel = Literal["Low", "Medium", "High"]


class CamelModel(BaseModel):
    """Python snake_case inside, camelCase on the wire (the TypeScript types use camelCase)."""
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class CustomerSegment(CamelModel):
    id: str
    name: SegmentName
    description: str
    customer_count: int
    avg_revenue: float
    avg_recency_days: float
    avg_frequency: float
    avg_monetary: float
    share: float
    color: str


class Customer(CamelModel):
    id: str
    country: str
    segment: SegmentName
    recency_days: int
    frequency: int
    monetary: float
    avg_order_value: float
    total_products: int
    last_purchase: str
    first_purchase: str
    churn_probability: float
    risk_level: RiskLevel
    # Explicit alias: to_camel would send "predictedValue90D" (capital D after the digit),
    # which the React page reads as undefined and crashes on (bug found 2026-12-02).
    predicted_value_90d: float = Field(alias="predictedValue90d")


class CustomerOrder(CamelModel):
    invoice_no: str
    date: str
    items: int
    amount: float
    top_product: str


class CustomerTimePoint(CamelModel):
    month: str
    spend: float
    orders: int


class RiskFactor(CamelModel):
    label: str
    weight: float
    note: str


class ProductRecommendation(CamelModel):
    customer_id: str
    product_id: str
    product_description: str
    score: float  # item-CF score = sum of cosine similarities to the customer's items (NOT a probability; can exceed 1)


class RecommendationPrediction(ProductRecommendation):
    """A /predictions/recommendations row: the recommendation plus the customer's segment.
    Why the extra field: the Predictions table used to look the segment up in the paginated
    /customers list (200 rows), so most rows showed "Unknown". The row now carries it."""
    segment: SegmentName


class CustomerDetail(Customer):
    timeline: list[CustomerTimePoint]
    orders: list[CustomerOrder]
    behavior: list[str]
    risk_factors: list[RiskFactor]
    recommendations: list[ProductRecommendation]
    cluster_x: float
    cluster_y: float


class ClusterPoint(CamelModel):
    id: str
    segment: str
    frequency: int
    monetary: float
    recency_days: int


class Product(CamelModel):
    id: str
    stock_code: str
    description: str
    category: str
    unit_price: float
    quantity_sold: int
    revenue: float
    customer_count: int
    popularity: float
    trend_pct: float


class ProductSalesPoint(CamelModel):
    month: str
    revenue: float
    quantity: int


class RelatedProduct(CamelModel):
    id: str
    description: str
    affinity: float


class BoughtTogether(CamelModel):
    id: str
    description: str
    support: float


class ProductDetail(Product):
    sales_history: list[ProductSalesPoint]
    related_products: list[RelatedProduct]
    bought_together: list[BoughtTogether]
    recommendation_score: float


class SalesPoint(CamelModel):
    date: str
    revenue: float
    orders: int
    quantity: int
    avg_order_value: float


class ForecastPoint(CamelModel):
    date: str
    predicted_revenue: float
    lower: float
    upper: float


class Forecast(CamelModel):
    horizon_days: int
    generated_at: str
    total_predicted_revenue: float
    confidence: float
    points: list[ForecastPoint]


class ChurnPrediction(CamelModel):
    customer_id: str
    churn_probability: float
    risk_level: RiskLevel
    predicted_at: str
    # Customer context the Predictions table displays. Previously the UI joined these rows
    # (top 500 by churn) against /customers (first 200 by predicted value): a client-side join
    # across two differently-paged lists, so most rows showed "Unknown" / "—" and the
    # "revenue at high risk" card summed to £0. Sending the context with the row removes the join.
    segment: SegmentName
    country: str
    recency_days: int
    monetary: float  # lifetime spend (£)


class ClvPrediction(CamelModel):
    customer_id: str
    predicted_value: float
    horizon_days: int
    segment: SegmentName  # same reason as ChurnPrediction: no client-side join needed
    country: str
    monetary: float


class ModelMetric(CamelModel):
    key: str  # stable id for lookups in the UI (e.g. "test_roc_auc"); label is for display only
    label: str
    value: float
    format: Literal["ratio", "currency", "percent", "number"]
    target: float | None = None


class TrendPoint(CamelModel):
    period: str
    value: float


class DriftItem(CamelModel):
    feature: str
    psi: float
    status: Literal["Stable", "Watch", "Drifting"]


class BucketCount(CamelModel):
    bucket: str
    count: int


class MLModel(CamelModel):
    id: str
    name: str
    version: str
    algorithm: str
    # "Not monitored" (D36): no drift report for this model, so nothing was checked; saying
    # "Healthy" there would claim a check that never ran.
    status: Literal["Healthy", "Degraded", "Training", "Not monitored"]
    last_trained: str
    prediction_count: int
    inference_latency_ms: float
    metrics: list[ModelMetric]
    performance_trend: list[TrendPoint]
    drift: list[DriftItem]
    prediction_distribution: list[BucketCount]


class KpiSummary(CamelModel):
    total_revenue: float
    total_orders: int
    total_customers: int
    avg_order_value: float
    revenue_change_pct: float
    orders_change_pct: float
    customers_change_pct: float
    aov_change_pct: float


class CountryRevenue(CamelModel):
    country: str
    code: str
    revenue: float


class RiskDistribution(CamelModel):
    level: RiskLevel
    count: int
    share: float
    # Sum of lifetime spend (£) of ALL customers in this band. An aggregate belongs on the
    # server: the UI only ever holds a page of customers, so summing there undercounts.
    lifetime_spend: float


class BusinessInsight(CamelModel):
    kind: Literal["Opportunity", "Watch", "Risk"]
    text: str


class Health(CamelModel):
    status: str
    as_of: str
    generated_at: str
    customers: int


SimDriverKey = Literal["recency_days", "n_invoices_90d", "spend_90d", "aov"]


class SimulationDriver(CamelModel):
    """One slider: its current value, the customer's real value, and the allowed range."""
    key: SimDriverKey
    label: str
    value: float
    baseline_value: float
    min: float
    max: float
    step: float


class SimulationResult(CamelModel):
    """Real-model what-if for one customer: moved drivers re-scored by churn + CLV models."""
    customer_id: str
    segment: SegmentName
    churn_probability: float
    risk_level: RiskLevel
    predicted_value_90d: float = Field(alias="predictedValue90d")
    baseline_churn_probability: float
    baseline_predicted_value_90d: float = Field(alias="baselinePredictedValue90d")
    drivers: list[SimulationDriver]
    extrapolated: bool
